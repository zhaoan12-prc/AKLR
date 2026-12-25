# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

import logging
from contextvars import ContextVar
from functools import cache
from typing import NamedTuple

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.hook import sglang_route, sglang_version, sglang_version_matches
from aklr.plugins.sglang.models import moe_blocks
from aklr.plugins.sglang.models.deepseek_v2.contract import (
    DEEPSEEK_V2_FP8_MOE,
    DEEPSEEK_V2_FP8_MOE_FRONT,
    DEEPSEEK_V2_MXFP4_MOE,
)

__all__ = ["deepseek_v2_fp8_moe", "deepseek_v2_fp8_moe_front", "deepseek_v2_mxfp4_moe"]

_LOGGER = logging.getLogger(__name__)


@api(DEEPSEEK_V2_MXFP4_MOE)
def deepseek_v2_mxfp4_moe(
    hidden_states,
    router_weight,
    correction_bias,
    w1,
    w1_scale,
    w2,
    w2_scale,
    topk,
    num_expert_group,
    topk_group,
    renormalize,
    scoring_func,
    routed_scaling_factor,
): ...


@api(DEEPSEEK_V2_FP8_MOE)
def deepseek_v2_fp8_moe(
    hidden_states,
    router_weight,
    correction_bias,
    w1,
    w1_scale,
    w2,
    w2_scale,
    topk,
    num_expert_group,
    topk_group,
    renormalize,
    scoring_func,
    routed_scaling_factor,
): ...


@api(DEEPSEEK_V2_FP8_MOE_FRONT)
def deepseek_v2_fp8_moe_front(
    hidden_states,
    router_weight,
    correction_bias,
    ep_size,
    block_m,
    topk_ids,
    topk_weights,
    x_fp8,
    x_scale,
    moe_out,
    sorted_token_ids,
    sorted_weights,
    sorted_expert_ids,
    num_valid_ids,
    num_token_non_padded=None,
    ep_rank=0,
    routed_scaling_factor=2.5,
): ...


@sglang_route(
    "sglang.srt.models.deepseek_v2.DeepseekV2MoE.forward_normal",
    versions=(">=0.5.23.dev20261120",),
)
def _moe_forward_normal(
    self,
    hidden_states,
    gemm_output_zero_allocator=None,
    input_ids=None,
    input_ids_global=None,
    skip_shared_experts=False,
    use_vision_topk=False,
    return_moe_output=False,
    leave_output_sum=False,
):
    """The MoE's router, top-k and experts, the shared one last, as one op call; then
    forward_normal's all-reduce unless a later step sums the ranks."""
    if _forward_normal_falls_back(
        self, skip_shared_experts, use_vision_topk, return_moe_output or leave_output_sum
    ):
        return FallbackReason.OUT_OF_CONTRACT
    if _expert_parallel():
        # a rank's share of the experts: the whole-layer ops hold every expert, the front op takes the steps
        # up to aiter's expert GEMMs
        return _ep_front_forward(self, hidden_states, gemm_output_zero_allocator)
    op, arguments = _moe_call(self, hidden_states)
    out = op(**arguments)
    if isinstance(out, FallbackReason) or not self.reduce_results:
        return out
    from sglang.srt.layers.moe import post_experts_all_reduce

    return post_experts_all_reduce(out)


# the experts' formats the ops take: Quark's MXFP4, fp8 at a scale per 128 x 128 block
_EXPERT_FORMATS = ("QuarkW4A4MXFp4MoE", "Fp8MoEMethod")


def _forward_normal_falls_back(mlp, skip_shared_experts, use_vision_topk, return_moe_output) -> bool:
    # the routed experts alone (the shared one apart) are another shape than the whole-layer ops' w1, which
    # holds the shared one last; a rank's share of them (expert parallelism) is the front op's
    return (
        skip_shared_experts
        or use_vision_topk
        or return_moe_output
        or (moe_blocks.masks_padded_rows() and not _expert_parallel())
        or moe_blocks.runtime_falls_back()
        # on an expert-parallel rank aiter runs the experts after the front op, which checks them itself
        or (not _expert_parallel() and moe_blocks.experts_fall_back(mlp.experts, _EXPERT_FORMATS))
        or mlp._fuse_shared_experts_inside_sbo
        or mlp.is_hash
        or mlp.gate.e_score_correction_bias_vl is not None
    )


def _moe_call(mlp, hidden_states):
    """The op for the experts' format, and its arguments: the module's weights and input."""
    experts, routing = mlp.experts, mlp.topk.topk_config
    grouped = routing.use_grouped_topk
    arguments = {
        "hidden_states": hidden_states,
        "router_weight": mlp.gate.weight,
        "correction_bias": _topk_bias(routing, hidden_states.dtype),
        "w1": experts.w13_weight,
        "w2": experts.w2_weight,
        "topk": routing.top_k - moe_blocks.fused_shared_experts(routing),
        "num_expert_group": routing.num_expert_group if grouped else 1,
        "topk_group": routing.topk_group if grouped else 1,
        "renormalize": routing.renormalize,
        "scoring_func": routing.scoring_func,
        "routed_scaling_factor": mlp.routed_scaling_factor,
    }
    if moe_blocks.experts_format(experts) == "Fp8MoEMethod":
        return deepseek_v2_fp8_moe, {
            **arguments,
            "w1_scale": experts.w13_weight_scale_inv,
            "w2_scale": experts.w2_weight_scale_inv,
        }
    return deepseek_v2_mxfp4_moe, {
        **arguments,
        "w1_scale": experts.w13_weight_scale,
        "w2_scale": experts.w2_weight_scale,
    }


@cache
def _native_preserves_fp32_bias():
    # Distribution metadata is constant for a serving process; do not read it
    # again on every layer of every forward.
    # The separately verified 0.5.23 release still casts bias to BF16; 1.0.0 keeps an fp32 bias
    # fp32 (select_experts).
    return sglang_version_matches(sglang_version(), (">=0.5.23.dev20261120,!=0.5.23",))


def _topk_bias(routing, logits_dtype):
    """The bias select_experts gives its native router on this verified version."""
    if _native_preserves_fp32_bias():
        return routing.correction_bias

    from sglang.srt.environ import envs
    from sglang.srt.layers.moe.topk import _use_aiter

    if _use_aiter and routing.use_grouped_topk and not envs.SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK.get():
        return routing.correction_bias_for_dtype(logits_dtype)
    return routing.correction_bias


# ---- expert parallelism: the front op (deepseek_v2_fp8_moe_front), aiter's experts --------------------------


def aiter_sort_block_m(rows: int) -> int:
    """The tile aiter's fused_moe sorts ``rows`` tokens at with no tuned config for per-1x128 fp8 experts:
    two-stage at 16 rows up to 32 tokens, its one-stage asm kernels' 32 above. A tuned config may take another,
    which the sort's hand-off learns."""
    return 16 if rows <= 32 else 32


def _front_bias(routing):
    """The correction bias in fp32, as the front op takes it: aiter's top-k widens a bf16 checkpoint's bias
    (GLM-5.3-Flash's) to fp32 exactly, and sglang keeps one copy of it per dtype."""
    import torch

    return routing.correction_bias_for_dtype(torch.float32)


def _expert_parallel() -> bool:
    from sglang.srt.runtime_context import get_parallel

    return get_parallel().moe_ep_size > 1


class _Front(NamedTuple):
    """One front launch's outputs that aiter's fused_moe takes in place of its own sort and quant, and what they
    are of: these routes of these rows, sorted at block_m."""

    hidden_states: object
    topk_ids: object
    topk_weights: object
    x_fp8: object
    x_scale: object
    sort: tuple
    moe_out: object
    block_m: int
    n_routed: int
    block_key: tuple
    sorted: bool = False


# the front launch of the experts call in progress on this thread, for aiter's fused_moe to take
_pending: ContextVar = ContextVar("aklr_deepseek_v2_fp8_moe_front", default=None)
# (expert weights' shape, rows) -> the block_m aiter's fused_moe sorted at, learned where it differed from
# aiter_sort_block_m
_block_ms: dict = {}
_SEEN: set = set()


def _said(line: str) -> None:
    """Log a line of the front's once per process."""
    if line not in _SEEN:
        _SEEN.add(line)
        _LOGGER.warning("aklr deepseek_v2 fp8 MoE front %s", line)


def _front_falls_back(mlp) -> bool:
    """Whether ``mlp`` routes or runs its experts other than as the front op and its hand-off take them: fp8
    experts at 128 x 128 block scales on aiter's fused_moe behind sglang's standard dispatch and expert mask,
    ungrouped sigmoid routing with an fp32 bias, renormalized and scaled inside the top-k, no fused shared
    expert, no expert remapping."""
    import torch
    from sglang.srt.layers.moe.topk import TopK

    routing = mlp.topk.topk_config
    bias = routing.correction_bias
    return (
        moe_blocks.experts_fall_back(mlp.experts, ("Fp8MoEMethod",), clamped_by_aiter=True)
        or not isinstance(mlp.topk, TopK)
        or mlp._fuse_shared_experts_inside_sbo
        or mlp.is_hash
        or mlp.gate.e_score_correction_bias_vl is not None
        or (routing.num_expert_group or 1) != 1
        or (routing.topk_group or 1) != 1
        or routing.custom_routing_function is not None
        or routing.scoring_func != "sigmoid"
        or not routing.renormalize
        or moe_blocks.fused_shared_experts(routing) != 0
        or routing.apply_routed_scaling_factor_on_output
        or not mlp.routed_scaling_factor_fused_in_topk
        or routing.routed_scaling_factor != mlp.routed_scaling_factor
        or bias is None
        or getattr(mlp.experts.dispatcher, "expert_mask_gpu", None) is None
        or getattr(mlp.topk, "waterfill_balancer", None) is not None
        or getattr(mlp.topk, "enable_waterfill", False)
        or type(mlp.gate.weight.data) is not torch.Tensor
    )


def _ep_front_forward(mlp, hidden_states, gemm_output_zero_allocator):
    """forward_normal (sglang 1.0.0) on an expert-parallel rank with the front op in place of the router GEMM,
    the top-k, the padded-row fills and, inside aiter's fused_moe, its sort, the zeroing of its output and its
    stage-1 quant: sglang's shared expert, its experts call on the front's routing (aiter takes the sort and the
    quant the launch wrote for exactly these routes, _install_handoff), the shared add and the all-reduce by its
    own methods. Where the layer or the call is not the op's, why, before anything ran."""
    import torch
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.models import deepseek_v2 as sglang_deepseek_v2
    from sglang.srt.runtime_context import get_parallel

    if hidden_states.shape[0] == 0 or _front_falls_back(mlp):
        return FallbackReason.OUT_OF_CONTRACT
    num_token_non_padded, dispatch_info = mlp.topk.routing_inputs()
    if dispatch_info is not None or mlp._maybe_quant_moe_input_once(hidden_states) is not None:
        return FallbackReason.OUT_OF_CONTRACT
    if not _install_handoff():
        return FallbackReason.OUT_OF_CONTRACT
    rows, model_dim = hidden_states.shape
    routing, w13 = mlp.topk.topk_config, mlp.experts.w13_weight
    n_routed, topk = mlp.gate.weight.shape[0], routing.top_k
    parallel = get_parallel()
    block_m = _block_ms.get((tuple(w13.shape), rows)) or aiter_sort_block_m(rows)
    sort_rows = -(-(rows * topk + n_routed * block_m - topk) // block_m) * block_m
    device = hidden_states.device
    if num_token_non_padded is not None and num_token_non_padded.dtype != torch.int32:
        num_token_non_padded = num_token_non_padded.int()
    operands = {
        "hidden_states": hidden_states,
        "router_weight": mlp.gate.weight,
        "correction_bias": _front_bias(routing),
        "ep_size": parallel.moe_ep_size,
        "block_m": block_m,
        "num_token_non_padded": None if num_token_non_padded is None else num_token_non_padded.reshape(1),
        "ep_rank": parallel.moe_ep_rank,
        "routed_scaling_factor": float(routing.routed_scaling_factor),
        "topk_ids": torch.empty((rows, topk), dtype=torch.int32, device=device),
        "topk_weights": torch.empty((rows, topk), dtype=torch.float32, device=device),
        "x_fp8": torch.empty((rows, model_dim), dtype=torch.float8_e4m3fn, device=device),
        "x_scale": torch.empty((rows, model_dim // 128), dtype=torch.float32, device=device),
        "moe_out": torch.empty_like(hidden_states),
        "sorted_token_ids": torch.empty(sort_rows, dtype=torch.int32, device=device),
        "sorted_weights": torch.empty(sort_rows, dtype=torch.float32, device=device),
        "sorted_expert_ids": torch.empty(sort_rows // block_m, dtype=torch.int32, device=device),
        "num_valid_ids": torch.empty(2, dtype=torch.int32, device=device),
    }
    # asked first: a call no kernel serves runs sglang's own forward, its shared expert included
    reason = deepseek_v2_fp8_moe_front.fallback_reason(**operands)
    if reason is not None:
        _said(f"stands aside at {rows} rows: {reason.value}")
        return reason
    defer_shared = not mlp.experts.moe_runner_config.inplace
    shared_output = None
    if not defer_shared:
        shared_output = mlp._forward_shared_experts(hidden_states, gemm_output_zero_allocator)
    out = deepseek_v2_fp8_moe_front(**operands)
    if isinstance(out, FallbackReason):
        # fallback_reason took the call a moment ago: nothing but a launch failure lands here
        raise RuntimeError(f"deepseek_v2_fp8_moe_front declined a call it took: {out.value}")
    ids, weights = operands["topk_ids"], operands["topk_weights"]
    front = _Front(
        hidden_states,
        ids,
        weights,
        operands["x_fp8"],
        operands["x_scale"],
        tuple(
            operands[name]
            for name in ("sorted_token_ids", "sorted_weights", "sorted_expert_ids", "num_valid_ids")
        ),
        operands["moe_out"],
        block_m,
        n_routed,
        tuple(w13.shape),
    )
    token = _pending.set(front)
    try:
        final_hidden_states = mlp.experts(hidden_states, StandardTopKOutput(weights, ids, None))
    finally:
        left = _pending.get()
        _pending.reset(token)
    if not left.sorted:
        _said(f"at {rows} rows: aiter sorted the routes itself (see the line before)")
    if defer_shared:
        shared_output = mlp._forward_shared_experts(hidden_states, gemm_output_zero_allocator)
    final_hidden_states = sglang_deepseek_v2.maybe_fuse_routed_scale_and_shared_add(
        mlp.experts,
        final_hidden_states,
        None if mlp._shared_expert_tp1 else shared_output,
        mlp.routed_scaling_factor,
    )
    return mlp._finalize_normal_output(final_hidden_states, shared_output)


@cache
def _install_handoff() -> bool:
    """Wrap aiter's per-1x128 input quant and its sort so that the experts call _ep_front_forward makes takes
    the front launch's stage-1 quant and sort: the quant of exactly the pending launch's rows, unscaled, unbounded
    and with untransposed scales (aiter's two-stage path; its one-stage asm kernels, and an asm stage 1, take
    transposed scales and quantize for themselves), returns x_fp8 and x_scale; its sort of exactly those routes
    with sglang's expert mask, at the launch's block_m and into no caller's buffer, returns the launch's arrays
    and zeroed output. Anything else goes to aiter (and sglang's patch of its sort) unchanged. False where this
    aiter has neither to wrap."""
    try:
        import aiter.fused_moe as fm

        inner_get_quant = fm.get_quant
        inner_sort = fm._moe_sorting_impl
    except (ImportError, AttributeError) as error:
        _said(f"is off: aiter has no get_quant / _moe_sorting_impl to hand the launch to ({error})")
        return False

    def get_quant(quant_type):
        quant = inner_get_quant(quant_type)
        if quant_type != fm.QuantType.per_1x128:
            return quant

        def quant_1x128(x, *args, **kwargs):
            front = _pending.get()
            if (
                front is not None
                and x is front.hidden_states
                and not args
                and kwargs.get("scale") is None
                and kwargs.get("num_rows") is None
                and "transpose_scale" not in kwargs
                and kwargs.get("quant_dtype") == front.x_fp8.dtype
            ):
                return front.x_fp8, front.x_scale
            return quant(x, *args, **kwargs)

        return quant_1x128

    def sorting_impl(
        topk_ids,
        topk_weights,
        num_experts,
        model_dim,
        moebuf_dtype,
        block_size,
        expert_mask,
        num_local_tokens,
        dispatch_policy,
        use_opus,
        return_local_topk_ids=False,
        accumulate=True,
        output_aux=False,
        **kwargs,
    ):
        front = _pending.get()
        if front is not None and topk_ids is front.topk_ids:
            rows = topk_ids.shape[0]
            if int(block_size) != front.block_m and int(block_size) in (16, 32, 64):
                # aiter's kernels for these rows take another tile: the launch sorts at it from the next call on
                _block_ms[(front.block_key, rows)] = int(block_size)
            if (
                topk_weights is front.topk_weights
                and int(block_size) == front.block_m
                and int(num_experts) == front.n_routed
                and int(model_dim) == front.moe_out.shape[1]
                and moebuf_dtype == front.moe_out.dtype
                and expert_mask is not None
                and num_local_tokens is None
                and not return_local_topk_ids
                and not output_aux
                and accumulate
                and kwargs.get("output") is None
            ):
                _pending.set(front._replace(sorted=True))
                return (*front.sort, front.moe_out)
            _said(
                f"leaves the sort to aiter at {rows} rows (block_m {block_size}, the launch's {front.block_m})"
            )
        return inner_sort(
            topk_ids,
            topk_weights,
            num_experts,
            model_dim,
            moebuf_dtype,
            block_size,
            expert_mask,
            num_local_tokens,
            dispatch_policy,
            use_opus,
            return_local_topk_ids=return_local_topk_ids,
            accumulate=accumulate,
            output_aux=output_aux,
            **kwargs,
        )

    fm.get_quant = get_quant
    fm._moe_sorting_impl = sorting_impl
    return True
