# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from collections.abc import Callable
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from vllm.config import DeviceConfig, VllmConfig
from vllm.config.lwd import LwdConnectionId
from vllm.v1.worker.gpu.lwd.cloud_input import LwdCloudBatchView

from vllm_ascend.worker.lwd_cloud_model.v2.cloud_input import (
    LwdAscendCloudInputAssembler,
)
from vllm_ascend.worker.lwd_cloud_model.v2.model_runner import (
    LwdAscendCloudModelRunnerV2,
)
from vllm_ascend.worker.lwd_hash.lwd_up_payload import LwdUpPayloadLayout


def _no_tail_assembler(enable_lookahead: bool) -> LwdAscendCloudInputAssembler:
    """An assembler for a model without hash-MoE or Engram layers: the UP
    payload carries the embeddings only."""
    assembler = LwdAscendCloudInputAssembler.__new__(LwdAscendCloudInputAssembler)
    super(LwdAscendCloudInputAssembler, assembler).__init__(
        device=torch.device("cpu"),
        hidden_size=2,
        max_num_tokens=4,
        enable_lookahead=enable_lookahead,
    )
    assembler.up_payload_layout = LwdUpPayloadLayout(hidden_size=2)
    assembler.lwd_hash_state = None
    assembler.lwd_engram_inputs = None
    return assembler


def test_non_endpoint_receives_payload_and_lookahead(monkeypatch) -> None:
    assembler = _no_tail_assembler(enable_lookahead=True)
    view = LwdCloudBatchView(
        req_ids=["r1"],
        idx_mapping_np=np.array([3]),
        num_scheduled_tokens=np.array([2], dtype=np.int32),
        num_computed_tokens_np=np.array([0], dtype=np.int32),
        prefill_len_np=np.array([4], dtype=np.int32),
        query_start_loc_np=np.array([0, 2], dtype=np.int32),
    )
    broadcasts = []

    def broadcast(tensor, *, src, group, async_op):
        broadcasts.append((tuple(tensor.shape), src, group, async_op))
        if tensor.ndim == 1:
            tensor.copy_(torch.arange(1, 5, dtype=torch.bfloat16))
        else:
            tensor.fill_(8)
        return SimpleNamespace(wait=lambda: None)

    group = SimpleNamespace(world_size=2, ranks=[4, 5], device_group="hccl")
    monkeypatch.setattr(
        "vllm_ascend.worker.lwd_cloud_model.v2.cloud_input.get_tp_group",
        lambda: group,
    )
    monkeypatch.setattr(
        "vllm_ascend.worker.lwd_cloud_model.v2.cloud_input.get_pcp_group",
        lambda: SimpleNamespace(world_size=1),
    )
    monkeypatch.setattr("torch.distributed.broadcast", broadcast)
    monkeypatch.setattr("torch.cuda.current_stream", lambda: SimpleNamespace())
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: None)
    inputs_embeds = torch.zeros((2, 2), dtype=torch.bfloat16)
    next_prompt_embeds = torch.zeros((4, 2), dtype=torch.bfloat16)

    assembler.stage_prompt_window(view, inputs_embeds, next_prompt_embeds)

    assert inputs_embeds.tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert next_prompt_embeds[3].tolist() == [8.0, 8.0]
    assert broadcasts == [((4,), 4, "hccl", True), ((1, 2), 4, "hccl", True)]


class _LocalPromptStage:
    """Whole-prompt rows of two four-token requests, two elements per row:
    row ``i`` of ``e0-r1`` is ``[2i + 1, 2i + 2]``, of ``e1-r2`` ``[2i + 10, 2i + 11]``."""

    def __init__(self) -> None:
        self._requests = {
            req_id: SimpleNamespace(host=torch.arange(first, first + 8, dtype=torch.bfloat16))
            for req_id, first in (("e0-r1", 1), ("e1-r2", 10))
        }
        self._consumed = dict.fromkeys(self._requests, 0)

    def take_req(self, req_id: str) -> SimpleNamespace:
        return self._requests[req_id]

    def recv_rows(self, req_id: str) -> int:
        return 4

    def consumed_rows(self, req_id: str) -> int:
        return self._consumed[req_id]

    def segment_for(self, req_id: str, n_rows: int) -> tuple[int, int, int]:
        return self._consumed[req_id] * 2, n_rows * 2, 0

    def consume(self, req_id: str, n_rows: int) -> None:
        self._consumed[req_id] += n_rows


def _mock_fan_out(
    monkeypatch,
    tp_group: SimpleNamespace,
    pcp_group: SimpleNamespace,
    fill: Callable[[torch.Tensor], None] | None = None,
) -> list[tuple[torch.Tensor, int, str]]:
    """Record `(tensor, src, group)` of every broadcast, deliver `fill` with
    each of them and stub the stream objects the staging uses."""
    broadcasts = []

    def broadcast(tensor, *, src, group, async_op):
        if fill is not None:
            fill(tensor)
        broadcasts.append((tensor.clone(), src, group))
        return SimpleNamespace(wait=lambda: None)

    class _Stream:
        def wait_event(self, event) -> None:
            pass

    class _Event:
        def record(self, stream=None) -> None:
            pass

    monkeypatch.setattr("torch.distributed.broadcast", broadcast)
    monkeypatch.setattr(
        "vllm_ascend.worker.lwd_cloud_model.v2.cloud_input.get_tp_group",
        lambda: tp_group,
    )
    monkeypatch.setattr(
        "vllm_ascend.worker.lwd_cloud_model.v2.cloud_input.get_pcp_group",
        lambda: pcp_group,
    )
    monkeypatch.setattr("torch.cuda.Stream", lambda device: _Stream())
    monkeypatch.setattr("torch.cuda.Event", _Event)
    monkeypatch.setattr("torch.cuda.stream", lambda stream: nullcontext())
    monkeypatch.setattr("torch.cuda.current_stream", lambda: _Stream())
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, stream: None)
    return broadcasts


def _bind_two_connections(
    assembler: LwdAscendCloudInputAssembler,
    stage: _LocalPromptStage,
    *,
    local_rank: int,
) -> LwdCloudBatchView:
    """Serve ``e0-*`` requests over edge 0's connection and ``e1-*`` over
    edge 1's, both ending at rank 4; return a batch with a request of each."""
    connections = [LwdConnectionId(0, 0, 0), LwdConnectionId(1, 0, 0)]
    assembler.bind_prompt_stage(
        stage,
        lambda req_id: connections[int(req_id[1])],
        {connections[0]: 4, connections[1]: 4},
        local_rank=local_rank,
    )
    return LwdCloudBatchView(
        req_ids=["e0-r1", "e1-r2"],
        idx_mapping_np=np.array([0, 1]),
        num_scheduled_tokens=np.array([2, 2], dtype=np.int32),
        num_computed_tokens_np=np.array([0, 0], dtype=np.int32),
        prefill_len_np=np.array([4, 4], dtype=np.int32),
        query_start_loc_np=np.array([0, 2, 4], dtype=np.int32),
    )


@pytest.mark.parametrize("pcp_size", [1, 2])
def test_mixed_connections_use_their_own_payload_and_lookahead_windows(monkeypatch, pcp_size) -> None:
    """Two connections of one DP both terminate at its leader rank. Each
    connection's windows are harvested from its own requests and fanned out
    on their own, in connection order: the payload, then the lookahead. Under
    PCP each of them first reaches the TP0 of the other PCP ranks."""
    assembler = _no_tail_assembler(enable_lookahead=True)
    stage = _LocalPromptStage()
    view = _bind_two_connections(assembler, stage, local_rank=4)
    hops = ["hccl"] if pcp_size == 1 else ["pcp", "hccl"]
    broadcasts = _mock_fan_out(
        monkeypatch,
        SimpleNamespace(world_size=2, ranks=[4, 5], rank_in_group=0, device_group="hccl"),
        SimpleNamespace(world_size=pcp_size, ranks=[4, 6][:pcp_size], device_group="pcp"),
    )
    inputs_embeds = torch.zeros((4, 2), dtype=torch.bfloat16)
    next_prompt_embeds = torch.zeros((2, 2), dtype=torch.bfloat16)

    assembler.stage_prompt_window(view, inputs_embeds, next_prompt_embeds)

    assert inputs_embeds.tolist() == [[1.0, 2.0], [3.0, 4.0], [10.0, 11.0], [12.0, 13.0]]
    assert next_prompt_embeds.tolist() == [[5.0, 6.0], [14.0, 15.0]]
    assert [(src, group) for _tensor, src, group in broadcasts] == [(4, group) for group in hops * 4]
    assert [tensor.tolist() for tensor, _src, _group in broadcasts[:: len(hops)]] == [
        [1.0, 2.0, 3.0, 4.0],
        [[5.0, 6.0]],
        [10.0, 11.0, 12.0, 13.0],
        [[14.0, 15.0]],
    ]
    assert stage.consumed_rows("e0-r1") == 2
    assert stage.consumed_rows("e1-r2") == 2


def test_two_connections_reach_the_tp0_of_another_pcp_rank_in_the_leaders_order(monkeypatch) -> None:
    """Under PCP only the leader reads the prompt stage. The TP0 of another
    PCP rank takes each connection's payload and lookahead over the PCP group
    and hands them to its own TP group, in the order the leader issues them."""
    assembler = _no_tail_assembler(enable_lookahead=True)
    stage = _LocalPromptStage()
    view = _bind_two_connections(assembler, stage, local_rank=6)
    broadcasts = _mock_fan_out(
        monkeypatch,
        SimpleNamespace(world_size=2, ranks=[6, 7], rank_in_group=0, device_group="hccl"),
        SimpleNamespace(world_size=2, ranks=[4, 6], device_group="pcp"),
        fill=lambda tensor: tensor.fill_(4),
    )
    inputs_embeds = torch.zeros((4, 2), dtype=torch.bfloat16)
    next_prompt_embeds = torch.zeros((2, 2), dtype=torch.bfloat16)

    assembler.stage_prompt_window(view, inputs_embeds, next_prompt_embeds)

    assert [(src, group) for _tensor, src, group in broadcasts] == [(4, "pcp"), (6, "hccl")] * 4
    assert [tuple(tensor.shape) for tensor, _src, _group in broadcasts] == [(4,), (4,), (1, 2), (1, 2)] * 2
    assert all((tensor == 4).all() for tensor, _src, _group in broadcasts)
    assert inputs_embeds.tolist() == [[4.0, 4.0]] * 4
    assert next_prompt_embeds.tolist() == [[4.0, 4.0]] * 2
    assert stage.consumed_rows("e0-r1") == 0
    assert stage.consumed_rows("e1-r2") == 0


def test_lwd_runner_selects_ascend_mtp_speculator(monkeypatch) -> None:
    runner = LwdAscendCloudModelRunnerV2.__new__(LwdAscendCloudModelRunnerV2)
    runner.vllm_config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    runner.vllm_config.speculative_config = SimpleNamespace(method="mtp")
    runner.device = torch.device("cpu")
    runner.speculative_config = runner.vllm_config.speculative_config
    speculator = Mock()
    monkeypatch.setattr(
        "vllm_ascend.worker.lwd_cloud_model.v2.model_runner.LwdAscendCloudMTPSpeculator",
        Mock(return_value=speculator),
    )

    assert runner.create_speculator() is speculator
