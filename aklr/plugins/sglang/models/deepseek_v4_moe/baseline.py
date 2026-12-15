# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang 0.5.23 runs on aiter on gfx950 for DeepSeek-V4's DeepseekV2MoE.forward_normal."""

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = ["DeepseekV4MoeBaseline"]


def _sglang_aiter_patched():
    """aiter's fused_moe as sglang's aiter runner calls it: AiterRunnerCore applies sglang's
    small-batch sort patch (apply_aiter_small_moe_sort_patch) before its first call. The patch
    wraps fused_moe with functools.wraps, so a patched one has __wrapped__; patch only once."""
    import aiter.fused_moe as fm

    if not hasattr(fm.fused_moe, "__wrapped__"):
        from sglang.kernels.ops.moe.moe_sorting_small import apply_aiter_small_moe_sort_patch

        apply_aiter_small_moe_sort_patch()
    return fm.fused_moe


class DeepseekV4MoeBaseline(OpBaseline):
    def baseline(
        self,
        *,
        hidden_states,
        router_weight,
        correction_bias,
        w1,
        w1_scale,
        w2,
        w2_scale,
        topk,
        renormalize,
        routed_scaling_factor=1.0,
        shared_scale=1.0,
        swiglu_limit,
        out_dtype=None,
        out=None,
    ):
        """forward_normal on one rank: MoEGate's router GEMM (aiter's tgemm.mm into bf16,
        aiter_dsv3_router_gemm), select_experts' aiter topk_gating (sqrtsoftplus) and sglang's
        fused_append_shared_experts, then aiter's fused_moe as AiterRunnerCore.run calls it for
        these experts (per_1x32, clamped SwiGLU, gate and up interleaved, sglang's sorting
        dispatch policy) with its MXFP8 activations, the dtype aiter picks past
        AITER_BF16_FP8_MOE_BOUND rows and the only one the route serves."""
        from aiter import ActivationType, QuantType, dtypes, topk_gating
        from aiter.ops.flydsl.moe_common import GateMode
        from aiter.tuned_gemm import tgemm
        from sglang.kernels.ops.moe.fused_moe_triton_kernels import fused_append_shared_experts
        from sglang.srt.layers.moe.moe_runner.aiter import _MOE_SORTING_DISPATCH_POLICY

        fused_moe = _sglang_aiter_patched()
        logits = tgemm.mm(hidden_states, router_weight, otype=hidden_states.dtype)
        n_tokens, n_routed = logits.shape
        routed_weights = torch.empty((n_tokens, topk), dtype=torch.float32, device=logits.device)
        routed_ids = torch.empty((n_tokens, topk), dtype=torch.int32, device=logits.device)
        topk_gating(
            routed_weights,
            routed_ids,
            logits,
            correction_bias,
            renormalize,
            routed_scaling_factor,
            score_func="sqrtsoftplus",
        )
        ids, weights = fused_append_shared_experts(routed_ids, routed_weights, 1, shared_scale, n_routed)
        return {
            "out": fused_moe(
                hidden_states,
                w1,
                w2,
                weights,
                ids,
                activation=ActivationType.Silu,
                quant_type=QuantType.per_1x32,
                w1_scale=w1_scale,
                w2_scale=w2_scale,
                swiglu_limit=swiglu_limit,
                gate_mode=GateMode.INTERLEAVE.value,
                quant_dtype_a=dtypes.fp8,
                moe_sorting_dispatch_policy=_MOE_SORTING_DISPATCH_POLICY,
            )
        }
