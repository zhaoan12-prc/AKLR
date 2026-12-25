# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What sglang runs on aiter on gfx950 for DeepseekV2MoE.forward_normal (sglang 0.5.23)."""

import torch

from aklr.core.contract.baseline import OpBaseline

__all__ = ["DeepseekV2Fp8MoeBaseline", "DeepseekV2Fp8MoeFrontBaseline", "DeepseekV2Mxfp4MoeBaseline"]


def _check_aiter_path():
    """Raise unless sglang takes the aiter path the baseline replays, chosen at import."""
    from sglang.srt.layers.quantization import unquant

    if not (unquant._use_aiter and unquant._is_gfx95):
        raise RuntimeError("sglang's aiter path is off: SGLANG_USE_AITER=1 on gfx950")


def _in_dtype(bias, dtype):
    """``bias`` in ``dtype``, cast once per tensor as sglang caches it
    (TopKConfig.correction_bias_for_dtype): sglang's fp32 bias reaches top-k in bf16."""
    if bias.dtype == dtype:
        return bias
    cast = getattr(bias, "_aklr_in_dtype", None)
    if cast is None or cast.dtype != dtype:
        cast = bias._aklr_in_dtype = bias.to(dtype)
    return cast


def _route(
    hidden_states,
    router_weight,
    correction_bias,
    topk,
    num_expert_group,
    topk_group,
    renormalize,
    routed_scaling_factor,
):
    """BF16-rounded router logits, then aiter's grouped top-k: (weights, ids).

    An fp32 bias routes on the logits promoted to fp32, as sglang since #44797; a bias in
    another dtype, the copy sglang 0.5.23 caches, routes in the logits' dtype.
    """
    from aiter import biased_grouped_topk
    from aiter.tuned_gemm import tgemm

    logits = tgemm.mm(hidden_states, router_weight, None, otype=hidden_states.dtype)
    if correction_bias.dtype == torch.float32:
        logits = logits.float()
    shape, device = (hidden_states.shape[0], topk), hidden_states.device
    weights = torch.empty(shape, dtype=torch.float32, device=device)
    ids = torch.empty(shape, dtype=torch.int32, device=device)
    biased_grouped_topk(
        logits,
        _in_dtype(correction_bias, logits.dtype),
        weights,
        ids,
        num_expert_group,
        topk_group,
        renormalize,
        routed_scaling_factor,
    )
    return weights, ids


class DeepseekV2Mxfp4MoeBaseline(OpBaseline):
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
        num_expert_group,
        topk_group,
        renormalize,
        scoring_func,
        routed_scaling_factor,
        out_dtype=None,
        out=None,
    ):
        """forward_normal on one rank: _route's top-k on the bias as sglang hands it to aiter (a bf16
        copy on 0.5.23, fp32 since #44797), sglang's shared-slot append and aiter's fused_moe on the
        MXFP4 experts at sglang's sorting dispatch policy."""
        _check_aiter_path()
        from aiter import ActivationType, QuantType
        from aiter.fused_moe import fused_moe
        from sglang.kernels.ops.moe.fused_moe_triton_kernels import fused_append_shared_experts
        from sglang.srt.layers.moe.moe_runner.aiter import _MOE_SORTING_DISPATCH_POLICY

        weights, ids = _route(
            hidden_states,
            router_weight,
            correction_bias,
            topk,
            num_expert_group,
            topk_group,
            renormalize,
            routed_scaling_factor,
        )
        ids, weights = fused_append_shared_experts(ids, weights, 1, 1.0, router_weight.shape[0])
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
                moe_sorting_dispatch_policy=_MOE_SORTING_DISPATCH_POLICY,
            )
        }


class DeepseekV2Fp8MoeBaseline(OpBaseline):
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
        num_expert_group,
        topk_group,
        renormalize,
        scoring_func,
        routed_scaling_factor,
        out_dtype=None,
        out=None,
    ):
        """forward_normal on one rank with fp8 experts at a scale per 128 x 128 block: _route's
        grouped top-k, sglang's shared-slot append and aiter's fused_moe at per_128x128 (it
        quantizes the activations per 1 x 128) at sglang's sorting dispatch policy. Not replayed:
        the small-batch sort patch sglang's aiter runner installs into aiter (process-wide, so it
        would change other ops' baselines too)."""
        _check_aiter_path()
        from aiter import ActivationType, QuantType
        from aiter.fused_moe import fused_moe
        from sglang.kernels.ops.moe.fused_moe_triton_kernels import fused_append_shared_experts
        from sglang.srt.layers.moe.moe_runner.aiter import _MOE_SORTING_DISPATCH_POLICY

        weights, ids = _route(
            hidden_states,
            router_weight,
            correction_bias,
            topk,
            num_expert_group,
            topk_group,
            renormalize,
            routed_scaling_factor,
        )
        ids, weights = fused_append_shared_experts(ids, weights, 1, 1.0, router_weight.shape[0])
        return {
            "out": fused_moe(
                hidden_states,
                w1,
                w2,
                weights,
                ids,
                activation=ActivationType.Silu,
                quant_type=QuantType.per_128x128,
                w1_scale=w1_scale,
                w2_scale=w2_scale,
                moe_sorting_dispatch_policy=_MOE_SORTING_DISPATCH_POLICY,
            )
        }


def _expert_mask(router_weight, ep_rank, ep_size):
    """sglang's expert mask of rank ep_rank (StandardDispatcher.expert_mask_gpu: 1 for its routed experts), made
    once per weight and rank as sglang makes it once per layer."""
    key = (int(ep_rank), int(ep_size))
    masks = getattr(router_weight, "_aklr_expert_masks", None)
    if masks is None:
        masks = router_weight._aklr_expert_masks = {}
    mask = masks.get(key)
    if mask is None:
        n_routed = router_weight.shape[0]
        n_local = n_routed // ep_size
        mask = torch.zeros(n_routed, dtype=torch.int32, device=router_weight.device)
        mask[ep_rank * n_local : (ep_rank + 1) * n_local] = 1
        masks[key] = mask
    return mask


class DeepseekV2Fp8MoeFrontBaseline(OpBaseline):
    def baseline(
        self,
        *,
        hidden_states,
        router_weight,
        correction_bias,
        topk_ids,
        ep_size,
        block_m,
        ep_rank=0,
        routed_scaling_factor=2.5,
        num_token_non_padded=None,
        **_,
    ):
        """forward_normal's steps up to aiter's first expert GEMM on one EP rank (sglang 1.0.0, aiter runner):
        _route (the router GEMM, the fp32 cast and aiter's biased_grouped_topk), sglang's padded-row fills on
        ROCm (ids 0, weights 0), then in aiter's fused_moe: its sort of the routes with sglang's expert mask at
        block_m, accumulating into the experts' output it zeroes, and its per-1x128 fp8 quant of the input.
        Not replayed: the small-batch sort patch sglang's aiter runner installs into aiter (process-wide)."""
        _check_aiter_path()
        import aiter
        from aiter.fused_moe import moe_sorting
        from sglang.srt.layers.moe.moe_runner.aiter import _MOE_SORTING_DISPATCH_POLICY
        from sglang.srt.layers.moe.topk import (
            _mask_topk_ids_padded_region,
            _zero_topk_weights_padded_region,
        )

        topk = topk_ids.shape[1]
        weights, ids = _route(
            hidden_states, router_weight, correction_bias, topk, 1, 1, True, routed_scaling_factor
        )
        if num_token_non_padded is not None:
            _mask_topk_ids_padded_region(ids, num_token_non_padded, fill_value=0)
            _zero_topk_weights_padded_region(weights, num_token_non_padded)
        sorted_ids, sorted_weights, sorted_expert_ids, num_valid_ids, moe_buf = moe_sorting(
            ids,
            weights,
            router_weight.shape[0],
            hidden_states.shape[1],
            hidden_states.dtype,
            block_m,
            expert_mask=_expert_mask(router_weight, ep_rank, ep_size),
            dispatch_policy=_MOE_SORTING_DISPATCH_POLICY,
        )[:5]
        x_fp8, x_scale = aiter.get_hip_quant(aiter.QuantType.per_1x128)(
            hidden_states, quant_dtype=aiter.dtypes.fp8
        )
        return {
            "topk_ids": ids,
            "topk_weights": weights,
            "x_fp8": x_fp8,
            "x_scale": x_scale,
            "moe_out": moe_buf,
            "sorted_token_ids": sorted_ids,
            "sorted_weights": sorted_weights,
            "sorted_expert_ids": sorted_expert_ids,
            "num_valid_ids": num_valid_ids,
        }
