# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from __future__ import annotations

from aklr.core.contract.op import OpContract
from aklr.core.contract.semantics import (
    DTYPE_TRAITS,
    MOE_MXFP8_SNR,
    DType,
    FiniteDistribution,
    GateUpInterleavedScales,
    GateUpInterleavedWeight,
    LecunNormalDistribution,
    LogUniformDistribution,
)
from aklr.core.contract.spec import (
    CompareSpec,
    DeterminismLevel,
    DTypeSpec,
    LayoutFact,
    LayoutVariant,
    LayoutVariantsSpec,
    ScalarSpec,
    TensorSpec,
    attr,
    axis,
    derived_axis,
)
from aklr.plugins.sglang.models.deepseek_v4_moe.baseline import DeepseekV4MoeBaseline
from aklr.plugins.sglang.models.deepseek_v4_moe.reference import DeepseekV4MoeReference

__all__ = ["CONTRACTS", "DEEPSEEK_V4_MOE"]

_FLOAT32_LARGEST = DTYPE_TRAITS["float32"].largest_finite_value
_SAME_AS_HIDDEN = DTypeSpec(same_as_tensor="hidden_states")
_FP4 = DTypeSpec(any_of=(DType.FLOAT4_E2M1,))
_E8M0 = DTypeSpec(any_of=(DType.FLOAT8_E8M0,))


def _e8m0_scales(fan_in: str) -> LogUniformDistribution:
    return LogUniformDistribution(
        log2_lo=f"-5 - bit_length({fan_in}) // 2", log2_hi=f"1 - bit_length({fan_in}) // 2"
    )


def _facts(shuffled: bool, scale_rank: int) -> tuple[LayoutFact, ...]:
    facts = {"w1.is_shuffled": shuffled, "w2.is_shuffled": shuffled, "w1_scale.ndim": scale_rank}
    return tuple(LayoutFact(location="tensor_attr", name=n, expected_value=v) for n, v in facts.items())


DEEPSEEK_V4_MOE = OpContract(
    contract_id="deepseek_v4_moe@1.0",
    description=(
        "sglang's DeepseekV2MoE of DeepSeek-V4 on one rank, its MXFP4 experts on aiter with the shared "
        "expert fused into the last slot: the router's logits hidden_states router_weight^T in "
        "hidden_states' dtype (MoEGate on ROCm); each token's topk routed experts by "
        "sqrt(softplus(logit)) + correction_bias, weighed with the unbiased scores, renormalized when "
        "renormalize, times routed_scaling_factor, and the shared expert n_routed at weight "
        "shared_scale (sglang's select_experts on aiter's topk_gating); each expert "
        "down(silu(min(gate, swiglu_limit)) * clamp(up, +-swiglu_limit)) of its MXFP4 weights, gate and "
        "up rows interleaved as sglang stores them for aiter, on MXFP8 activations (aiter's fused_moe "
        "past AITER_BF16_FP8_MOE_BOUND rows); out is their weighted sum on this rank, which sglang sums "
        "over the ranks."
    ),
    op_type="deepseek_v4_moe",
    axes={
        "n_tokens": axis("Tokens in this call.", 1, 65536, is_var=True),
        "model_dim": axis("Hidden size.", 256, 16384, multiple_of=256),
        "n_routed": axis("Routed experts: the router's rows.", 64, 1024, multiple_of=64),
        "inter_dim": axis("Expert intermediate size on this rank.", 128, 16384, multiple_of=128),
        "n_experts": derived_axis("Expert slots: the routed experts, then the shared one.", "n_routed + 1"),
        "gate_up_rows": derived_axis("w1 rows: gate and up.", "2 * inter_dim"),
        "model_blocks": derived_axis("w1 scale columns.", "model_dim // 32"),
        "inter_blocks": derived_axis("w2 scale columns.", "inter_dim // 32"),
    },
    attrs={
        "topk": attr("Routed experts per token, the shared one not counted.", 6, param_name="topk"),
        "renormalize": attr(
            "Whether the routed weights are divided by their sum.", True, param_name="renormalize"
        ),
    },
    constraints=(
        "topk <= n_routed",
        # aiter's wave64 topk_gating holds n_routed // 64 experts per lane, sorted by a network
        "n_routed == 64 or n_routed == 128 or n_routed == 256 or n_routed == 384",
    ),
    inputs={
        "hidden_states": TensorSpec(
            description="The MoE's input on this rank.",
            shape=("n_tokens", "model_dim"),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16,)),
            distribution=FiniteDistribution(),
        ),
        "router_weight": TensorSpec(
            description="Router projection (MoEGate.weight).",
            shape=("n_routed", "model_dim"),
            dtype=_SAME_AS_HIDDEN,
            distribution=LecunNormalDistribution(fan_in="model_dim"),
            lifetime="weight",
        ),
        "correction_bias": TensorSpec(
            description=(
                "Added to the scores to pick experts; never weighs them. sglang holds DeepSeek-V4's in "
                "bf16 under an fp8 checkpoint on aiter (MoEGate)."
            ),
            shape=("n_routed",),
            dtype=DTypeSpec(any_of=(DType.BFLOAT16, DType.FLOAT32)),
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
        "w1": TensorSpec(
            description="Gate-up projection per expert: gate rows, then up rows.",
            shape=("n_experts", "gate_up_rows", "model_dim"),
            dtype=_FP4,
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
        "w1_scale": TensorSpec(
            description="Per 1 x 32 block of w1.",
            shape=("n_experts", "gate_up_rows", "model_blocks"),
            dtype=_E8M0,
            distribution=_e8m0_scales("model_dim"),
            lifetime="weight",
        ),
        "w2": TensorSpec(
            description="Down projection per expert.",
            shape=("n_experts", "model_dim", "inter_dim"),
            dtype=_FP4,
            distribution=FiniteDistribution(),
            lifetime="weight",
        ),
        "w2_scale": TensorSpec(
            description="Per 1 x 32 block of w2.",
            shape=("n_experts", "model_dim", "inter_blocks"),
            dtype=_E8M0,
            distribution=_e8m0_scales("inter_dim"),
            lifetime="weight",
        ),
        "routed_scaling_factor": ScalarSpec(
            description="Multiplies the routed weights only: DeepSeek-V4-Pro's 2.5.",
            dtype=DType.FLOAT32,
            interval=(2.0**-126, _FLOAT32_LARGEST),
            default=1.0,
        ),
        "shared_scale": ScalarSpec(
            description="The shared expert's weight (sglang's fused_shared_experts_scaling_factor).",
            dtype=DType.FLOAT32,
            interval=(-_FLOAT32_LARGEST, _FLOAT32_LARGEST),
            default=1.0,
        ),
        "swiglu_limit": ScalarSpec(
            description="Clamped SwiGLU bound: gate at most this, up within +/- this. DeepSeek-V4's 10.",
            dtype=DType.FLOAT32,
            # as fused_moe@1.0's clamped SwiGLU: validated from DeepSeek-V4's 10
            interval=(7.0, _FLOAT32_LARGEST),
        ),
    },
    outputs={
        "out": TensorSpec(
            description="The experts' output on this rank, before sglang's all-reduce sums the ranks'.",
            shape=("n_tokens", "model_dim"),
            dtype=_SAME_AS_HIDDEN.model_copy(update={"param_name": "out_dtype"}),
            error_bounds=MOE_MXFP8_SNR,
        )
    },
    # sglang's layout for aiter on gfx950: aiter's shuffle with gate and up interleaved, the scales 2-D
    # (fused_moe@1.0's gate_up_interleaved); row-major weights have no kernel
    layout_variants=LayoutVariantsSpec(
        by_name={
            "row_major": LayoutVariant(layouts={}, detect_facts=_facts(False, 3)),
            "gate_up_interleaved": LayoutVariant(
                layouts={
                    "w1": GateUpInterleavedWeight(gate_up=True),
                    "w2": GateUpInterleavedWeight(gate_up=False),
                    "w1_scale": GateUpInterleavedScales(gate_up=True),
                    "w2_scale": GateUpInterleavedScales(gate_up=False),
                },
                detect_facts=_facts(True, 2),
            ),
        }
    ),
    # Bounded, not bitwise: stage 2 sums each token's experts with atomics.
    compare=CompareSpec(determinism=DeterminismLevel.BOUNDED),
    reference=DeepseekV4MoeReference(),
    baseline=DeepseekV4MoeBaseline(),
)

CONTRACTS = (DEEPSEEK_V4_MOE,)
