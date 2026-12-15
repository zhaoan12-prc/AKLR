# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the contract says, in torch, in fp32: every input decoded to fp32 and nothing rounded in
between but what sglang 0.5.23 rounds on aiter: the router's logits to hidden_states' dtype
(MoEGate's tgemm), and each expert GEMM's input to MXFP8 (aiter's fused_moe on fp8 activations)."""

import torch
import torch.nn.functional as F

from aklr.core.contract.reference import OpReference
from aklr.core.contract.semantics import rounded_to_bfloat16
from aklr.plugins.aiter.provider.fused_moe.reference import mxfp4_weight, mxfp8
from aklr.plugins.sglang.layers.moe_topk.reference import DeepseekV4RouterReference

__all__ = ["DeepseekV4MoeReference"]


class DeepseekV4MoeReference(OpReference):
    def reference(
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
        **_,
    ):
        """On hidden_states, each token's routed experts and the shared one (the last slot), as
        deepseek_v4_router@1.0 picks and weighs them on the router's bf16 logits (aiter's
        topk_gating, ties as its wave64 kernel ranks them), each expert
        down(silu(min(gate, limit)) * clamp(up, -limit, limit)) of its dequantized MXFP4 weights,
        weighed and summed. Rounding points: the logits round to bf16; each expert's input rounds
        to MXFP8 (fp8 e4m3 at an e8m0 scale per 1 x 32), its gated product to bf16 and then to
        MXFP8; out to its dtype."""
        x = hidden_states.float()
        logits = rounded_to_bfloat16(x @ router_weight.float().T)
        n_tokens, n_routed = logits.shape
        routing = DeepseekV4RouterReference().reference(
            router_logits=logits,
            correction_bias=correction_bias,
            topk_ids=torch.empty((n_tokens, topk + 1), dtype=torch.int32, device=x.device),
            n_shared=1,
            renormalize=renormalize,
            routed_scaling_factor=routed_scaling_factor,
            shared_scale=shared_scale,
        )
        ids, weights = routing["topk_ids"].long(), routing["topk_weights"].float()
        xq = mxfp8(x)
        out = torch.zeros_like(x)
        for e in ids.unique().tolist():
            tokens, slots = (ids == e).nonzero(as_tuple=True)
            gate, up = (xq[tokens] @ mxfp4_weight(w1[e], w1_scale[e]).T).chunk(2, dim=-1)
            gate, up = gate.clamp(max=swiglu_limit), up.clamp(-swiglu_limit, swiglu_limit)
            gated = mxfp8(rounded_to_bfloat16(F.silu(gate) * up))
            down = gated @ mxfp4_weight(w2[e], w2_scale[e]).T
            out.index_add_(0, tokens, weights[tokens, slots, None] * down)
        return {"out": out.to(hidden_states.dtype)}
