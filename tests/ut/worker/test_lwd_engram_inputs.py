# SPDX-License-Identifier: Apache-2.0

from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch
from vllm.config import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.lwd.cloud_input import (
    LwdCloudBatchView,
    LwdPcpRowLayout,
    LwdPromptWindow,
    LwdStagedWindow,
)
from vllm.v1.worker.gpu.pcp_manager import PCPManager

from vllm_ascend.worker.lwd_cloud_model.lwd_embed_lookup import (
    _LWD_MISS,
    LWD_NO_EMBED_ROW,
    LwdEmbedLookup,
)
from vllm_ascend.worker.lwd_cloud_model.lwd_engram_inputs import LwdEngramBatchView, LwdEngramDims, LwdEngramInputs
from vllm_ascend.worker.lwd_cloud_model.lwd_host_stage import LwdReqEmbed
from vllm_ascend.worker.lwd_cloud_model.v2.cloud_input import LwdAscendCloudInputAssembler
from vllm_ascend.worker.lwd_cloud_model.v2.model_state import LwdAscendCloudEngramModelState
from vllm_ascend.worker.lwd_hash.lwd_up_payload import LwdUpPayloadLayout

_DIMS = LwdEngramDims(
    num_layers=1,
    num_hash_cols=2,
    max_ngram_size=3,
    image_token_id=10,
    image_pad_token_id=11,
)
_PROMPT_LEN = 8
"""Prompt length of the request every PCP batch below schedules rows 0-3 of."""


def test_engram_record_starts_with_a_prefix_hit_chunk() -> None:
    weight = torch.tensor([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0]], dtype=torch.bfloat16)
    dims = LwdEngramDims(
        num_layers=1,
        num_hash_cols=1,
        max_ngram_size=3,
        image_token_id=10,
        image_pad_token_id=11,
    )
    inputs = LwdEngramInputs(
        dims,
        torch.device("cpu"),
        LwdEmbedLookup(weight, vocab_start=0, vocab_size=4),
        max_num_tokens=4,
        max_num_reqs=1,
        num_spec_tokens=0,
    )

    inputs.add_prompt_chunk("req", start=2, prompt_len=4, spans=[], embeds=weight[2:])

    record = inputs._records["req"]
    assert record.tail_complete
    assert record.tail_cells.tolist() == [3, 2]


def _stage_v2_engram_prompt() -> tuple[LwdAscendCloudInputAssembler, LwdEngramInputs]:
    weight = torch.tensor([[0.0, 1.0], [2.0, 3.0]], dtype=torch.bfloat16)
    hashes = torch.tensor([[[101, 102]], [[103, 104]]], dtype=torch.int32)
    layout = LwdUpPayloadLayout(hidden_size=2, num_engram_layers=1, num_engram_cols=2)
    packed = layout.pack(weight, engram_hashes=hashes)
    dims = LwdEngramDims(
        num_layers=1,
        num_hash_cols=2,
        max_ngram_size=3,
        image_token_id=10,
        image_pad_token_id=11,
    )
    engram = LwdEngramInputs(
        dims,
        torch.device("cpu"),
        LwdEmbedLookup(weight, vocab_start=0, vocab_size=2),
        max_num_tokens=2,
        max_num_reqs=1,
        num_spec_tokens=0,
    )
    assembler = LwdAscendCloudInputAssembler.__new__(LwdAscendCloudInputAssembler)
    super(LwdAscendCloudInputAssembler, assembler).__init__(
        device=torch.device("cpu"),
        hidden_size=2,
        max_num_tokens=2,
        enable_lookahead=False,
    )
    assembler.up_payload_layout = layout
    assembler.lwd_hash_state = None
    assembler._lwd_image_spans = {}
    assembler._lwd_prompt_lens = {}
    assembler.bind_engram_inputs(engram)
    assembler.add_engram_request("req", prompt_len=2, spans=[])
    request = LwdReqEmbed(
        req_id="req",
        host=packed,
        numel=4,
        prompt_rows=2,
        hidden_size=2,
        tail_off=4,
        tail_sizes=(0, 8),
    )
    assembler.prompt_stage = SimpleNamespace(take_req=lambda req_id: request)
    plan = [LwdPromptWindow("req", 0, 0, 2)]
    device_payload = torch.empty_like(packed)
    device_payload[:4].copy_(packed[:4])

    assembler._stage_window_extras(plan, device_payload, 4)

    assert assembler._elements_per_row() == 10
    torch.testing.assert_close(device_payload, packed)
    view = LwdCloudBatchView(
        req_ids=["req"],
        idx_mapping_np=np.array([0]),
        num_scheduled_tokens=np.array([2], dtype=np.int32),
        num_computed_tokens_np=np.array([0], dtype=np.int32),
        prefill_len_np=np.array([2], dtype=np.int32),
        query_start_loc_np=np.array([0, 2], dtype=np.int32),
    )
    assembler._inject_window_extras(LwdStagedWindow(device_payload, None, plan), view)
    assert engram._records["req"].tail_cells.tolist() == [1, 0]
    torch.testing.assert_close(engram._hashes[:2], hashes)
    return assembler, engram


def test_v2_up_engram_segments_stage_and_inject() -> None:
    _stage_v2_engram_prompt()


def _engram_state(engram: LwdEngramInputs, num_reqs: int, staging: dict, monkeypatch) -> LwdAscendCloudEngramModelState:
    """An LWD Engram cloud state around ``engram`` on the CPU, with the native
    lookback gather stubbed out: the LWD window replaces what it collects."""
    state = LwdAscendCloudEngramModelState.__new__(LwdAscendCloudEngramModelState)
    state._cg_mode = CUDAGraphMode.NONE
    state.kvpp_is_dummy_run = False
    state.device = torch.device("cpu")
    state.pcp_context = None
    state.lwd_engram_inputs = engram
    state.lookback_token_ids = torch.full((num_reqs, engram.dims.lookback_depth), -1, dtype=torch.int32)
    state._lwd_engram_staging = staging
    state.model = SimpleNamespace(prepare_engram_graph_inputs=lambda num_tokens: {})
    gather_kernel = MagicMock()
    gather_kernel.__getitem__.return_value = lambda *args, **kwargs: None
    monkeypatch.setattr(
        "vllm_ascend.ops.triton.engram_lookback._gather_lookback_kernel",
        gather_kernel,
    )
    return state


def _req_states(prompt_lens: list[int]) -> SimpleNamespace:
    num_reqs = len(prompt_lens)
    return SimpleNamespace(
        prompt_len=SimpleNamespace(np=np.array(prompt_lens, dtype=np.int32)),
        all_token_ids=SimpleNamespace(gpu=torch.zeros((num_reqs, 16), dtype=torch.int32)),
        num_computed_tokens=SimpleNamespace(gpu=torch.zeros(num_reqs, dtype=torch.int32)),
    )


def _batch(req_ids: list[str], starts: list[int], token_ids: list[list[int]]) -> SimpleNamespace:
    """A batch of one chunk per request: request ``i`` schedules
    ``token_ids[i]`` from computed-token offset ``starts[i]``."""
    counts = [len(ids) for ids in token_ids]
    return SimpleNamespace(
        req_ids=req_ids,
        num_reqs=len(req_ids),
        num_tokens=sum(counts),
        num_tokens_after_padding=sum(counts),
        is_dummy=False,
        num_scheduled_tokens=np.array(counts, dtype=np.int32),
        num_computed_tokens_np=np.array(starts, dtype=np.int32),
        idx_mapping_np=np.arange(len(req_ids)),
        idx_mapping=torch.arange(len(req_ids)),
        input_ids=torch.tensor([token for ids in token_ids for token in ids], dtype=torch.int32),
        positions=torch.cat([torch.arange(start, start + count) for start, count in zip(starts, counts)]),
        query_start_loc=torch.tensor([0, *np.cumsum(counts)], dtype=torch.int32),
    )


def test_v2_engram_rebuilds_prefill_decode_and_full_inputs(monkeypatch) -> None:
    _, engram = _stage_v2_engram_prompt()
    state = _engram_state(engram, num_reqs=1, staging={}, monkeypatch=monkeypatch)
    req_states = _req_states([2])

    prefill = state.prepare_engram_inputs(_batch(["req"], [0], [[99, 99]]), req_states)

    assert prefill["input_ids"].tolist() == [0, 0]
    assert engram.device_inputs()["external_rows"][:2].all()
    assert state._engram_inputs["input_ids"].data_ptr() == prefill["input_ids"].data_ptr()
    engram.end_step()

    decode = state.prepare_engram_inputs(_batch(["req"], [2], [[7]]), req_states)

    assert decode["input_ids"].tolist() == [7]
    assert decode["lookback_token_ids"][0].tolist() == [1, 0]
    assert engram.device_inputs() == {}
    assert state._engram_inputs["input_ids"].data_ptr() == decode["input_ids"].data_ptr()

    engram.end_step()
    state._engram_inputs = None
    state._cg_mode = CUDAGraphMode.FULL
    state._engram_graph_inputs = {
        "engram_query_start_loc": torch.zeros(2, dtype=torch.int32),
        "engram_valid_token_count": torch.zeros(1, dtype=torch.int32),
    }

    full = state.prepare_engram_inputs(_batch(["req"], [0], [[99, 99]]), req_states)

    assert full["input_ids"].tolist() == [0, 0]
    assert full["external_rows"][:2].all()
    assert full["external_hashes"].shape == (2, 1, 2)
    assert full["engram_query_start_loc"].tolist() == [0, 2]
    assert full["engram_valid_token_count"].item() == 2


_PCP_SCHEDULED_ROWS = 4
"""Rows of the prompt the request of every PCP batch below schedules."""
_PCP_HASHES = torch.arange(101, 109, dtype=torch.int32).view(_PCP_SCHEDULED_ROWS, 1, 2)


def _pcp_local_batch(monkeypatch, pcp_rank: int) -> tuple[PCPManager, InputBatch]:
    """Rank ``pcp_rank``'s batch for one request scheduling the first rows of
    its prompt, partitioned by a real PCP manager: PCP=2 gives every rank its
    head and its tail chunk, one row each."""
    num_tokens = _PCP_SCHEDULED_ROWS
    monkeypatch.setattr(
        "vllm.v1.worker.gpu.pcp_manager.async_tensor_h2d",
        lambda value, device=None, dtype=None, out=None: (
            out.copy_(torch.as_tensor(value)) if out is not None else torch.as_tensor(value)
        ),
    )
    buffers = InputBuffers(4, num_tokens, torch.device("cpu"))
    batch = InputBatch.make_dummy(1, num_tokens, buffers, is_padding=False)
    buffers.input_ids[:num_tokens] = torch.arange(num_tokens)
    global_batch = replace(
        batch,
        req_ids=["r1"],
        num_scheduled_tokens=np.array([num_tokens], dtype=np.int32),
        query_start_loc=buffers.query_start_loc[:2],
        query_start_loc_np=np.array([0, num_tokens], dtype=np.int32),
        num_computed_tokens_np=np.zeros(1, dtype=np.int32),
        prefill_len_np=np.array([_PROMPT_LEN], dtype=np.int32),
        is_prefilling_np=np.array([True]),
        has_prefill=True,
        input_ids=buffers.input_ids[:num_tokens],
        positions=buffers.positions[:num_tokens],
        is_padding=buffers.is_padding[:num_tokens],
    )
    manager = PCPManager(
        pcp_world_size=2,
        pcp_rank=pcp_rank,
        device=torch.device("cpu"),
        shard_decode_requests=False,
        max_num_reqs=4,
        max_num_tokens=num_tokens,
    )
    local = manager.partition_batch(
        global_batch,
        BatchExecutionDescriptor(CUDAGraphMode.NONE, num_tokens, None),
    )
    return manager, local


def _pcp_engram_inputs() -> LwdEngramInputs:
    table = torch.tensor([[0.0, 1.0], [2.0, 3.0]], dtype=torch.bfloat16)
    return LwdEngramInputs(
        _DIMS,
        torch.device("cpu"),
        LwdEmbedLookup(table, vocab_start=0, vocab_size=2),
        max_num_tokens=8,
        max_num_reqs=4,
        num_spec_tokens=0,
    )


def _stage_on_host(src: np.ndarray, n: int) -> torch.Tensor:
    return torch.as_tensor(np.array(src[:n], copy=True))


def _pcp_local_view(local: InputBatch) -> LwdEngramBatchView:
    return LwdEngramBatchView(
        req_ids=local.req_ids,
        num_computed_tokens=local.num_computed_tokens_np[: local.num_reqs],
        num_prompt_tokens=np.full(local.num_reqs, _PROMPT_LEN, dtype=np.int32),
    )


@pytest.mark.parametrize("pcp_rank, global_rows", [(0, [0, 3]), (1, [1, 2])])
def test_pcp_prompt_hashes_are_gathered_into_the_rank_local_rows(monkeypatch, pcp_rank, global_rows) -> None:
    """Under PCP the UP hashes arrive in the rows of the global batch the
    prompt window is planned in, while the model reads this rank's rows: the
    head and the tail chunk of the request."""
    manager, local = _pcp_local_batch(monkeypatch, pcp_rank)
    assert local.req_ids == ["r1", "r1"]
    engram = _pcp_engram_inputs()
    engram.add_prompt_chunk("r1", 0, _PROMPT_LEN, [], torch.zeros(4, 2, dtype=torch.bfloat16))
    engram.write_prompt_hashes("r1", 0, _PCP_HASHES, LwdPcpRowLayout(manager.local_gather_idx, local.num_tokens))

    engram.plan_step(_pcp_local_view(local), local.num_scheduled_tokens, _stage_on_host)
    ids = engram.model_input_ids(local.input_ids, local.num_tokens)

    assert ids.tolist() == [0, 0]
    external = engram.device_inputs()
    assert external["external_hashes"][:2].tolist() == _PCP_HASHES[global_rows].tolist()
    assert external["external_rows"][:2].all()


def test_pcp_prompt_rows_of_a_request_without_up_hashes_are_rejected(
    monkeypatch,
) -> None:
    """A rank's rows of one request are told apart by request, not by batch
    row: hashes received for another request leave them without any."""
    manager, local = _pcp_local_batch(monkeypatch, 0)
    engram = _pcp_engram_inputs()
    engram.add_prompt_chunk("r1", 0, _PROMPT_LEN, [], torch.zeros(4, 2, dtype=torch.bfloat16))
    engram.write_prompt_hashes("r2", 0, _PCP_HASHES, LwdPcpRowLayout(manager.local_gather_idx, local.num_tokens))

    with pytest.raises(ValueError, match=r"prompt rows \[0, 1\) of r1 have no UP Engram hashes"):
        engram.plan_step(_pcp_local_view(local), local.num_scheduled_tokens, _stage_on_host)


def _host_staging() -> dict[str, SimpleNamespace]:
    """Staging that keeps the row codes and the window on the host."""
    return {
        name: SimpleNamespace(stage_to_device=lambda src, n: torch.as_tensor(np.array(src[:n], copy=True)))
        for name in ("engram_row_codes", "engram_window")
    }


def test_pcp_engram_hash_runs_on_the_rank_local_rows(monkeypatch) -> None:
    """The native state hashes the global batch under PCP and selects the
    local rows afterwards. LWD hands the hash the model's own rows instead,
    so its ids, positions and request offsets must share one row space."""
    engram = _pcp_engram_inputs()
    state = _engram_state(engram, 4, _host_staging(), monkeypatch)
    # Nothing of the global batch may be read: its stand-in has no attribute.
    state.pcp_context = SimpleNamespace(global_batch=object(), local_token_indices=torch.tensor([0, 3]))
    engram.add_prompt_chunk("r1", 0, _PROMPT_LEN, [], torch.zeros(4, 2, dtype=torch.bfloat16))
    engram.write_prompt_hashes("r1", 0, _PCP_HASHES, LwdPcpRowLayout(torch.tensor([0, 3]), 2))

    model_inputs = state.prepare_engram_inputs(
        _batch(["r1", "r1"], [0, 3], [[9], [9]]), _req_states([_PROMPT_LEN, _PROMPT_LEN])
    )

    inputs = state._engram_inputs
    assert inputs["token_indices"] is None
    assert inputs["positions"].tolist() == [0, 3]
    assert inputs["query_start_loc"].tolist() == [0, 1, 2]
    assert inputs["input_ids"].shape == inputs["positions"].shape
    assert model_inputs["external_hashes"][:2].tolist() == _PCP_HASHES[[0, 3]].tolist()


def test_pcp_full_decode_graph_locates_requests_in_the_rank_local_rows(
    monkeypatch,
) -> None:
    """The FULL decode graph hashes the model's local inputs and locates
    their requests by the offsets published here: under PCP those are the
    rank-local ones, not the global batch's."""
    engram = _pcp_engram_inputs()
    state = _engram_state(engram, 4, _host_staging(), monkeypatch)
    state.pcp_context = SimpleNamespace(global_batch=object(), local_token_indices=torch.tensor([1]))
    state._cg_mode = CUDAGraphMode.FULL
    state._engram_graph_inputs = {
        "engram_query_start_loc": torch.zeros(3, dtype=torch.int32),
        "engram_valid_token_count": torch.zeros(1, dtype=torch.int32),
    }

    full = state.prepare_engram_inputs(_batch(["r2", "r3"], [8, 9], [[7], [8]]), _req_states([4, 4]))

    assert full["engram_query_start_loc"].tolist() == [0, 1, 2]
    assert full["engram_valid_token_count"].item() == 2


def test_embed_lookup_reduces_over_the_pcp_group_after_the_tp_group(
    monkeypatch,
) -> None:
    """With the PCP x TP vocabulary sharding the id of a prompt-tail row can
    live on another PCP rank's shard of the table."""
    table = torch.tensor([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0], [6.0, 7.0]], dtype=torch.bfloat16)
    lookup = LwdEmbedLookup(table[:2], vocab_start=0, vocab_size=4)
    other_shard = torch.tensor([_LWD_MISS, 2, _LWD_MISS], dtype=torch.int64)
    reductions = []

    def all_reduce(found, *, op, group):
        reductions.append(group)
        torch.minimum(found, other_shard, out=found)

    monkeypatch.setattr("torch.distributed.is_initialized", lambda: True)
    monkeypatch.setattr("torch.distributed.all_reduce", all_reduce)
    monkeypatch.setattr(
        "vllm.distributed.get_tp_group",
        lambda: SimpleNamespace(world_size=1, device_group="tp"),
    )
    monkeypatch.setattr(
        "vllm.distributed.get_pcp_group",
        lambda: SimpleNamespace(world_size=2, device_group="pcp"),
    )

    ids = lookup.lookup(torch.stack([table[0], table[2], table[1] + 1]))

    assert ids == [0, 2, LWD_NO_EMBED_ROW]
    assert reductions == ["pcp"]
