# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.runtime.dispatch import FallbackReason, api
from aklr.plugins.sglang.layers.moe_topk.api import _falls_back as _router_falls_back
from aklr.plugins.sglang.layers.moe_topk.dsv4_moe_experts_route import _interleaved as _runner_interleaves
from aklr.plugins.sglang.models import moe_blocks
from aklr.plugins.sglang.models.deepseek_v4_moe.contract import DEEPSEEK_V4_MOE

__all__ = ["deepseek_v4_moe", "forward_normal"]


@api(DEEPSEEK_V4_MOE)
def deepseek_v4_moe(
    hidden_states,
    router_weight,
    correction_bias,
    w1,
    w1_scale,
    w2,
    w2_scale,
    swiglu_limit,
    topk,
    renormalize,
    routed_scaling_factor=1.0,
    shared_scale=1.0,
    out_dtype=None,
    out=None,
): ...


def forward_normal(
    mlp,
    hidden_states,
    skip_shared_experts=False,
    use_vision_topk=False,
    return_moe_output=False,
    leave_output_sum=False,
):
    """sglang's DeepseekV2MoE.forward_normal for a DeepSeek-V4 block on ROCm (MoEGate's router GEMM,
    select_experts' sqrtsoftplus top-k with the shared expert fused into the last slot, aiter's
    fused_moe on the MXFP4 experts) as one op call, then what forward_normal does with the experts'
    output: the MoEOutput a later step merges, or the all-reduce. A FallbackReason for every other
    block, the hash-routed layers (DeepSeek-V4's first num_hash_layers, top-k by token id) included.
    The route on forward_normal (models/deepseek_v2) asks it for the blocks its own ops leave."""
    arguments = _moe_arguments(mlp, hidden_states, skip_shared_experts or use_vision_topk)
    if arguments is None:
        return FallbackReason.OUT_OF_CONTRACT
    out = deepseek_v4_moe(**arguments)
    if isinstance(out, FallbackReason):
        return out
    if return_moe_output or leave_output_sum:
        from sglang.srt.models.deepseek_v2 import MoEOutput

        return MoEOutput(
            routed=out,
            shared=None,
            experts=mlp.experts,
            routed_scaling_factor=mlp.routed_scaling_factor,
            shared_is_replicated=mlp._shared_expert_tp1,
        )
    if not mlp.reduce_results:
        return out
    from sglang.srt.layers.moe import post_experts_all_reduce

    return post_experts_all_reduce(out)


def _block_falls_back(mlp, hidden_states) -> bool:
    """Whether sglang computes this block's router and top-k other than as the op does: the
    hash-routed top-k, a shared expert apart from the routed ones, sglang's split-K or tiny router
    GEMMs (fp32 logits), or a router other than aiter's sqrtsoftplus topk_gating with the shared
    expert appended (as deepseek_v4_router@1.0 takes it)."""
    if mlp.is_hash:  # HashTopK has no topk_config
        return True
    gate, routing = mlp.gate, mlp.topk.topk_config
    n_tokens = hidden_states.shape[0]
    if (
        mlp._fuse_shared_experts_inside_sbo
        or mlp.shared_experts is not None
        or mlp.num_fused_shared_experts != 1
        or not mlp.routed_scaling_factor_fused_in_topk
        # MoEGate's bf16 logits from aiter's tgemm.mm, not its fp32 split-K or tiny GEMM
        or gate.e_score_correction_bias_vl is not None
        or gate.weight.dtype != hidden_states.dtype
        or n_tokens <= gate.tiny_router_gemm_max_tokens
        or n_tokens <= gate.rocm_router_max_tokens
    ):
        return True
    from sglang.srt.layers.moe import topk as sglang_topk

    return (
        moe_blocks.runtime_falls_back()
        or moe_blocks.masks_padded_rows()
        or _router_falls_back(sglang_topk, routing, None)
        or routing.num_shared_topk_slots != 1
        or _experts_fall_back(mlp.experts)
    )


def _experts_fall_back(experts) -> bool:
    """Whether ``experts`` run other than as the op's: DeepSeek-V4's MXFP4 experts (sglang's
    Fp8MoEMethod with is_fp4_expert) on AiterRunnerCore, which hands them to aiter's fused_moe."""
    if (
        moe_blocks.experts_format(experts) != "Fp8MoEMethod"
        or type(experts).__name__ != "FusedMoE"
        or type(experts.dispatcher).__name__ != "StandardDispatcher"
        or experts.reduce_results
        or not experts.quant_method.is_fp4_expert
    ):
        return True
    runner = getattr(experts.quant_method, "runner", None)
    if runner is None or not runner.runner_backend.is_aiter():
        return True
    config = runner.config
    return (
        config.activation != "silu"
        or not config.is_gated
        or config.apply_router_weight_on_input
        or config.no_combine
        or config.gemm1_alpha is not None
        or config.gemm1_clamp_limit is not None
        or _publishes_moe_output()
    )


def _quant_info_falls_back(info, runner_config, hidden_states) -> bool:
    """Whether AiterRunnerCore runs these experts other than on aiter's fused_moe with a clamped
    SwiGLU on gate and up interleaved and MXFP8 activations at this row count."""
    from aiter import ActivationType, QuantType, dtypes
    from aiter.fused_moe import resolve_activation_dtype
    from aiter.ops.flydsl.moe_common import GateMode

    return (
        info.quant_type.value != "per_1x32"
        or info.swiglu_limit <= 0
        or info.a13_scale is not None
        or info.a2_scale is not None
        or info.b13 is not None
        or info.b2 is not None
        or info.expert_mask is not None
        or info.doweight_stage1
        or info.hidden_pad
        or info.intermediate_pad
        or not _gate_up_interleaved(info, runner_config)
        or not getattr(info.w13_weight, "is_shuffled", False)
        # the activations aiter's fused_moe quantizes to at this row count (AITER_BF16_FP8_MOE_BOUND)
        or not (
            info.fp8_activations
            or resolve_activation_dtype(
                QuantType.per_1x32,
                info.w13_weight.dtype,
                activation=ActivationType.Silu,
                gate_mode=GateMode.INTERLEAVE,
                M=hidden_states.shape[0],
                gate_up_interleave=getattr(info.w13_weight, "gate_up_interleave", None),
            )
            == dtypes.fp8
        )
        or _runs_smallm(info, hidden_states)
    )


def _gate_up_interleaved(info, runner_config) -> bool:
    """Whether aiter's fused_moe gets gate and up interleaved: the gate_mode sglang's quant info
    names, else (0.5.23's and 1.0.0's MXFP4 experts name none) the one AiterRunnerCore picks."""
    from aiter.ops.flydsl.moe_common import GateMode

    if info.fused_moe_kwargs:
        return info.fused_moe_kwargs == {"gate_mode": GateMode.INTERLEAVE.value}
    return _runner_interleaves(runner_config)


def _runs_smallm(info, hidden_states) -> bool:
    """Whether AiterRunnerCore may take its small-M MoE kernel (bf16 activations) instead of
    aiter's fused_moe: at its hidden size, with MXFP8 activations not forced."""
    from sglang.kernels.ops.moe import smallm_moe_gfx950

    return (
        not info.fp8_activations
        and hidden_states.shape[1] == smallm_moe_gfx950.DIM
        and smallm_moe_gfx950.smallm_moe_enabled()
    )


def _publishes_moe_output() -> bool:
    """Whether sglang (1.0.0's zero_copy_context) hands aiter a destination for this block's
    output, which the op does not write."""
    try:
        from sglang.srt.layers import zero_copy_context
    except ImportError:
        return False
    return zero_copy_context.ctx.moe_output is not None


def _moe_arguments(mlp, hidden_states, off_block) -> dict | None:
    """The op's arguments, the block's input, router and experts as sglang hands them to aiter;
    None when sglang computes this call other than as the op does."""
    import torch

    if (
        hidden_states.shape[0] == 0
        or off_block
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_contiguous()
        or _block_falls_back(mlp, hidden_states)
    ):
        return None
    experts, routing = mlp.experts, mlp.topk.topk_config
    info = experts.quant_method.maybe_get_hip_aiter_quant_info(experts)
    if info is None or _quant_info_falls_back(info, experts.quant_method.runner.config, hidden_states):
        return None
    shared_scale = routing.fused_shared_experts_scaling_factor
    return {
        "hidden_states": hidden_states,
        "router_weight": mlp.gate.weight,
        "correction_bias": routing.correction_bias,
        "w1": info.w13_weight,
        "w1_scale": info.w13_scale,
        "w2": info.w2_weight,
        "w2_scale": info.w2_scale,
        "swiglu_limit": info.swiglu_limit,
        "topk": routing.top_k - routing.num_shared_topk_slots,
        "renormalize": routing.renormalize,
        "routed_scaling_factor": routing.routed_scaling_factor,
        "shared_scale": 1.0 if shared_scale is None else shared_scale,
    }
