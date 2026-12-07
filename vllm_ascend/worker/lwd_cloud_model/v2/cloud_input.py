# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.

from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.config.lwd import LwdConnectionId
from vllm.distributed.parallel_state import get_pcp_group, get_tp_group
from vllm.v1.worker.gpu.lwd.cloud_input import (
    LwdCloudBatchView,
    LwdCloudInputAssembler,
    LwdPromptStage,
    LwdPromptWindow,
    LwdStagedWindow,
)

from vllm_ascend.worker.lwd_cloud_model.lwd_engram_inputs import (
    LwdEngramInputs,
    lwd_check_image_placeholder_spans,
)
from vllm_ascend.worker.lwd_hash.lwd_hash_routing import (
    LwdHashRoutingState,
    hash_layer_count,
)
from vllm_ascend.worker.lwd_hash.lwd_up_payload import LwdUpPayloadLayout


def _pcp_buffer(buffer: torch.Tensor, pcp_enabled: bool) -> torch.Tensor | None:
    return torch.zeros_like(buffer) if pcp_enabled else None


class LwdAscendCloudInputAssembler(LwdCloudInputAssembler):
    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        device: torch.device,
        hidden_size: int,
        max_num_tokens: int,
        enable_lookahead: bool,
        prompt_stage: LwdPromptStage | None = None,
    ) -> None:
        super().__init__(
            device=device,
            hidden_size=hidden_size,
            max_num_tokens=max_num_tokens,
            enable_lookahead=enable_lookahead,
            prompt_stage=prompt_stage,
        )
        self.lwd_hash_state: LwdHashRoutingState | None = None
        self.lwd_engram_inputs: LwdEngramInputs | None = None
        self._lwd_image_spans: dict[str, list[int]] = {}
        self._lwd_prompt_lens: dict[str, int] = {}
        config = vllm_config.model_config.hf_config
        self.up_payload_layout = LwdUpPayloadLayout.from_hf_config(hidden_size, config)
        num_hash_layers = hash_layer_count(config)
        self.num_hash_layers = num_hash_layers
        self.num_experts_per_tok = getattr(config, "num_experts_per_tok", 0)
        if num_hash_layers and vllm_config.lwd_config is not None:
            parallel = vllm_config.parallel_config
            if parallel.data_parallel_size != 1 or parallel.decode_context_parallel_size != 1:
                raise ValueError("LWD Hash routing requires DP=DCP=1")
            self.lwd_hash_state = LwdHashRoutingState(
                num_hash_layers,
                config.num_experts_per_tok,
                config.n_routed_experts,
            )
            self._lwd_hash_experts = torch.zeros(
                (max_num_tokens, num_hash_layers, self.num_experts_per_tok),
                dtype=torch.int32,
                device=device,
            )
            self._lwd_hash_prompt_mask = torch.zeros(max_num_tokens, dtype=torch.bool, device=device)
            self._lwd_hash_token_ids = torch.zeros(max_num_tokens, dtype=torch.int64, device=device)
            self._lwd_hash_placeholder_ids = torch.zeros_like(self._lwd_hash_token_ids)
            self._lwd_hash_step_tokens: int | None = None
            # PCP builds the hash context in global-batch rows and gathers the
            # rank's rows out of it; the global copy lives in these buffers.
            pcp_enabled = parallel.prefill_context_parallel_size > 1
            self._lwd_hash_experts_global = _pcp_buffer(self._lwd_hash_experts, pcp_enabled)
            self._lwd_hash_prompt_mask_global = _pcp_buffer(self._lwd_hash_prompt_mask, pcp_enabled)

    def bind_engram_inputs(self, engram_inputs: LwdEngramInputs) -> None:
        self.lwd_engram_inputs = engram_inputs

    def add_engram_request(self, req_id: str, prompt_len: int, spans: list[int]) -> None:
        lwd_check_image_placeholder_spans(req_id, spans, self.lwd_engram_inputs is not None)
        self._lwd_prompt_lens[req_id] = prompt_len
        self._lwd_image_spans.pop(req_id, None)
        if spans:
            self._lwd_image_spans[req_id] = spans

    def release_engram_request(self, req_id: str) -> None:
        self._lwd_prompt_lens.pop(req_id, None)
        self._lwd_image_spans.pop(req_id, None)
        if self.lwd_engram_inputs is not None:
            self.lwd_engram_inputs.release(req_id)

    def image_token_id_at(self, req_id: str, position: int) -> int | None:
        spans = self._lwd_image_spans.get(req_id, ())
        for start, length, token_id in zip(spans[::3], spans[1::3], spans[2::3]):
            if start <= position < start + length:
                return token_id
        return None

    def _up_source_rank(self, connection: LwdConnectionId, ranks: list[int]) -> int:
        if self._up_src_ranks is None:
            return ranks[0]
        return self._up_src_ranks[connection]

    def _harvest_window(
        self,
        plan: list[LwdPromptWindow],
        next_prompt_embeds: torch.Tensor,
        view: LwdCloudBatchView,
        connection: LwdConnectionId,
    ) -> LwdStagedWindow:
        tp = get_tp_group()
        source_rank = self._up_source_rank(connection, tp.ranks)
        if source_rank == self._local_rank:
            device_payload, window_index, _ = super()._harvest_window(
                plan,
                next_prompt_embeds,
                view,
                connection,
            )
        else:
            numel = sum(window.rows for window in plan) * self._elements_per_row()
            device_payload = torch.empty(numel, dtype=torch.bfloat16, device=self.device)
            window_index = None
        self._fan_out_from_endpoint(device_payload, connection)
        return LwdStagedWindow(device_payload, window_index, plan)

    def _fan_out_from_endpoint(self, tensor: torch.Tensor, connection: LwdConnectionId) -> None:
        """Deliver `tensor`, held by the endpoint, to every rank of the DP.

        The endpoint is the (PCP 0, TP 0) rank. It first reaches the TP0 rank
        of the other PCP ranks over the PCP group, and each of them then
        broadcasts within its own TP group. Both hops are issued in the same
        order on every rank and disappear at PCP=1 / TP=1.
        """
        import torch.distributed as dist

        tp = get_tp_group()
        pcp = get_pcp_group()
        source_rank = self._up_source_rank(connection, tp.ranks)
        if pcp.world_size > 1 and tp.rank_in_group == 0 and source_rank == pcp.ranks[0]:
            dist.broadcast(tensor, src=source_rank, group=pcp.device_group, async_op=True).wait()
        if tp.world_size > 1:
            dist.broadcast(tensor, src=tp.ranks[0], group=tp.device_group, async_op=True).wait()

    def _broadcast_lookahead(
        self,
        plan: list[LwdPromptWindow],
        next_prompt_embeds: torch.Tensor,
        view: LwdCloudBatchView,
        connection: LwdConnectionId,
    ) -> None:
        if not self.enable_lookahead:
            return
        indices = self._lookahead_indices(plan, view)
        if not indices:
            return
        tp = get_tp_group()
        if tp.world_size == 1 and get_pcp_group().world_size == 1:
            return
        index_tensor = torch.tensor(indices, dtype=torch.int64, device=self.device)
        lookahead = next_prompt_embeds.index_select(0, index_tensor)
        self._fan_out_from_endpoint(lookahead, connection)
        next_prompt_embeds.index_copy_(0, index_tensor, lookahead)

    def _elements_per_row(self) -> int:
        return self.up_payload_layout.bytes_per_token

    def stage_prompt_window(
        self,
        view: LwdCloudBatchView,
        inputs_embeds: torch.Tensor,
        next_prompt_embeds: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> None:
        super().stage_prompt_window(view, inputs_embeds, next_prompt_embeds, input_ids)
        # Populate request expert IDs from the received windows before reading them.
        self._prepare_hash_batch(view, input_ids)

    def _prepare_hash_batch(self, view: LwdCloudBatchView, input_ids: torch.Tensor | None) -> None:
        """Publish this step's hash routing context over the model's rows.

        The prompt window, and with it the expert IDs the edge routed, is
        planned in the batch's own rows. Under PCP those are the global rows,
        while the model runs on this rank's rows: the context is then built
        globally and gathered with the view's row layout. The token ids come
        from the rank-local `input_ids` either way, as the model reads them.
        """
        if self.lwd_hash_state is None:
            return
        layout = view.pcp_layout
        step_tokens = layout.num_local_tokens if layout is not None else int(view.num_scheduled_tokens.sum())
        self._lwd_hash_step_tokens = step_tokens
        self._lwd_hash_prompt_mask.zero_()
        self._lwd_hash_token_ids.zero_()
        if input_ids is not None:
            self._lwd_hash_token_ids[: input_ids.shape[0]].copy_(input_ids)
        if not self._prompt_plan(view):
            return
        batch, mask = self.lwd_hash_state.build_batch(
            view.req_ids,
            view.num_scheduled_tokens,
            view.num_computed_tokens_np,
            view.prefill_len_np,
        )
        self._lwd_hash_experts.zero_()
        if layout is None:
            self._lwd_hash_experts[: batch.shape[0]].copy_(batch)
            self._lwd_hash_prompt_mask[: mask.shape[0]].copy_(mask)
            return
        experts_global = self._lwd_hash_experts_global
        mask_global = self._lwd_hash_prompt_mask_global
        assert experts_global is not None and mask_global is not None
        experts_global[: batch.shape[0]].copy_(batch)
        mask_global[: mask.shape[0]].copy_(mask)
        # Only the real rows are gathered: padding rows point at global row 0
        # and keep the zeroed context.
        real_rows = layout.local_gather_idx[:step_tokens]
        self._lwd_hash_experts[:step_tokens].copy_(experts_global.index_select(0, real_rows))
        self._lwd_hash_prompt_mask[:step_tokens].copy_(mask_global.index_select(0, real_rows))

    def _stage_window_extras(
        self,
        plan: list[LwdPromptWindow],
        device_payload: torch.Tensor,
        embed_offset: int,
    ) -> None:
        tail_offset = embed_offset
        assert self.prompt_stage is not None
        for segment_index, per_row in enumerate(self.up_payload_layout.tail_sizes_per_token):
            if per_row == 0:
                continue
            for window in plan:
                request = self.prompt_stage.take_req(window.req_id)
                assert request is not None
                tail_start, _ = request.tail_range_at(segment_index, window.start, window.rows)
                numel = window.rows * per_row
                device_payload[tail_offset : tail_offset + numel].copy_(
                    request.host[tail_start : tail_start + numel], non_blocking=True
                )
                tail_offset += numel

    def _inject_window_extras(
        self,
        staged: LwdStagedWindow,
        view: LwdCloudBatchView,
    ) -> None:
        layout = self.up_payload_layout
        if layout.num_engram_layers and self.lwd_engram_inputs is None:
            raise RuntimeError("[LWD] MRV2 received Engram hashes without the Engram state")
        total_rows = sum(window.rows for window in staged.plan)
        hash_offset = total_rows * self.hidden_size
        engram_offset = hash_offset + total_rows * layout.hash_bytes_per_token
        row = 0
        for window in staged.plan:
            if self.lwd_hash_state is not None:
                tail_start = hash_offset + row * layout.hash_bytes_per_token
                tail_end = tail_start + window.rows * layout.hash_bytes_per_token
                expert_ids = self._decode_expert_ids(staged.device_payload[tail_start:tail_end], window.rows)
                self.lwd_hash_state.add_chunk(
                    window.req_id,
                    int(view.prefill_len_np[window.req_index]),
                    window.start,
                    expert_ids,
                )
            if self.lwd_engram_inputs is not None:
                tail_start = engram_offset + row * layout.engram_bytes_per_token
                tail_end = tail_start + window.rows * layout.engram_bytes_per_token
                hashes = self._decode_engram_hashes(staged.device_payload[tail_start:tail_end], window.rows)
                embed_start = row * self.hidden_size
                embed_end = embed_start + window.rows * self.hidden_size
                embeds = staged.device_payload[embed_start:embed_end].view(window.rows, self.hidden_size)
                self.lwd_engram_inputs.add_prompt_chunk(
                    window.req_id,
                    window.start,
                    self._lwd_prompt_lens[window.req_id],
                    self._lwd_image_spans.get(window.req_id, []),
                    embeds,
                )
                # The output rows are the view's: global under PCP, where the
                # Engram state keeps them until it gathers this rank's rows.
                output = int(view.query_start_loc_np[window.req_index])
                self.lwd_engram_inputs.write_prompt_hashes(window.req_id, output, hashes, view.pcp_layout)
            row += window.rows

    def _decode_expert_ids(self, seg: torch.Tensor, rows: int) -> torch.Tensor:
        return (
            seg.contiguous()
            .to(torch.uint8)
            .view(torch.int32)
            .view(rows, self.num_hash_layers, self.num_experts_per_tok)
        )

    def _decode_engram_hashes(self, seg: torch.Tensor, rows: int) -> torch.Tensor:
        layout = self.up_payload_layout
        return (
            seg.contiguous()
            .to(torch.uint8)
            .view(torch.int32)
            .view(rows, layout.num_engram_layers, layout.num_engram_cols)
        )

    def clear_hash_step(self) -> None:
        if self.lwd_hash_state is None:
            return
        self._lwd_hash_step_tokens = None
        self._lwd_hash_prompt_mask.zero_()
        self._lwd_hash_token_ids.zero_()

    def release_hash_request(self, req_id: str) -> None:
        if self.lwd_hash_state is not None:
            self.lwd_hash_state.discard(req_id)

    def hash_model_inputs(self, num_tokens: int) -> dict[str, Any]:
        if self.lwd_hash_state is None:
            return {}
        return {"input_ids": self._lwd_hash_placeholder_ids[:num_tokens]}

    def publish_hash_forward_context(self, context: Any, num_tokens: int) -> None:
        if self.lwd_hash_state is None:
            return
        if num_tokens > self.max_num_tokens:
            raise ValueError("[LWD] hash model inputs exceed the fixed buffer")
        step_tokens = self._lwd_hash_step_tokens
        if step_tokens is None:
            self._lwd_hash_token_ids.zero_()
        elif step_tokens > num_tokens:
            raise ValueError("[LWD] hash real rows exceed model input rows")
        context.input_ids = self._lwd_hash_token_ids[:num_tokens]
        context.lwd_hash_expert_ids = self._lwd_hash_experts[:num_tokens]
        context.lwd_hash_prompt_mask = self._lwd_hash_prompt_mask[:num_tokens]
