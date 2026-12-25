# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the model routes leave to sglang before asking an op, on stand-ins of sglang 0.5.23 (and of 0.5.22's
forward context, for a route that declares both) and, for Kimi-K3.1, 1.0.0. And Kimi-K3.1's MoE front as one op
inside the route on its fused forward: what it takes, what it leaves, the routing it stages for sglang's top-k,
and the sort of the routes it registers with aiter for the experts' call and for no other."""

import contextlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.contract.fastkey import FastKeyCodec, FastKeyFnGenerator
from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.layers.moe_topk import api as moe_topk
from aklr.plugins.sglang.models.deepseek_v2 import api as deepseek_v2
from aklr.plugins.sglang.models.forward_mla_rocm import api as forward_mla_rocm
from aklr.plugins.sglang.models.kimi_k3 import api as kimi_k3
from aklr.plugins.sglang.models.kimi_k3 import failstop
from aklr.plugins.sglang.models.kimi_k3.contract import KIMI_K3_MOE_FUSED_FRONT_SORTED
from aklr.plugins.sglang.models.qwen2_moe import api as qwen2_moe
from aklr.plugins.sglang.models.qwen3_5 import api as qwen3_5
from aklr.plugins.sglang.models.qwen3_moe import api as qwen3_moe
from aklr.plugins.sglang.models.qwen3_next import api as qwen3_next

ROUTES = {declared.target: declared.route for declared in hook.routes()}
DEEPSEEK_V2_MOE = ROUTES["sglang.srt.models.deepseek_v2.DeepseekV2MoE.forward_normal"]
QWEN2_ROUTER_EXPERTS = ROUTES["sglang.srt.models.qwen2_moe.Qwen2MoeSparseMoeBlock._forward_router_experts"]
QWEN3_MOE = ROUTES["sglang.srt.models.qwen3_moe.Qwen3MoeSparseMoeBlock.forward_normal"]
DCP_V_PROJECT = ROUTES[
    "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm"
    ".DeepseekMLARocmForwardMixin._dcp_project_partials"
]
MLA_OUTPUT_GATE = ROUTES["sglang.srt.models.kimi_k3.KimiK3MLAAttention._compute_output_gate"]
DCP_VERIFY = ROUTES["sglang.srt.layers.attention.aiter_backend.AiterAttnBackend._forward_verify_dcp"]
GDN = {
    qwen3_5: ROUTES["sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet.forward"],
    qwen3_next: ROUTES["sglang.srt.models.qwen3_next.Qwen3GatedDeltaNet.forward"],
}
K31_MOE_FRONT = ROUTES["sglang.srt.models.kimi_k3_amd.moe.KimiK3MoEHipMixin._forward_shared_casting_routed"]
K31_FRONT_GEMM = ROUTES["sglang.srt.models.kimi_k3._k3_bf16_gemm"]
ROUTE_RADIX4 = ROUTES["sglang.kernels.ops.moe.moe_route_radix4.route_radix4"]
BIASED_TOPK = ROUTES["sglang.srt.layers.moe.topk.biased_grouped_topk"]


@pytest.fixture
def moe_checks(monkeypatch):
    """The checks after DeepSeek-V2's own, recorded when reached, which send the call back to sglang."""
    reached = []
    monkeypatch.setattr(deepseek_v2.moe_blocks, "runtime_falls_back", lambda: reached.append(True) or True)
    # one rank holds all the experts: the whole-layer ops' path, not the front op's
    moe_ep_size(monkeypatch, 1)
    for op in ("deepseek_v2_mxfp4_moe", "deepseek_v2_fp8_moe"):
        monkeypatch.setattr(deepseek_v2, op, lambda **_: pytest.fail("an op was asked"))
    return reached


def moe_ep_size(monkeypatch, size):
    """sglang's runtime context, its parallel config ``size`` expert-parallel ranks wide."""
    module = ModuleType("sglang.srt.runtime_context")
    module.get_parallel = lambda: SimpleNamespace(moe_ep_size=size)
    monkeypatch.setitem(sys.modules, module.__name__, module)


def padding_bound(bound):
    """sglang 0.5.23's forward context, its MoE padding bound ``bound``."""
    return SimpleNamespace(moe_num_token_non_padded=lambda: bound)


def forward_context(monkeypatch, context):
    """sglang's forward context module, ``context`` the active context."""
    module = ModuleType("sglang.srt.model_executor.forward_context")
    module.has_forward_context = lambda: True
    module.get_forward_context = lambda: context
    monkeypatch.setitem(sys.modules, module.__name__, module)


@pytest.mark.parametrize(
    ("bound", "masked"), [(None, False), (torch.tensor([3]), True)], ids=["no_padding", "padded_rows"]
)
def test_a_deepseek_v2_moe_whose_padded_rows_sglang_masks_stays_on_sglang(
    monkeypatch, moe_checks, bound, masked
):
    """sglang 0.5.23's top-k masks padded rows by the forward context's bound, no longer an argument."""
    forward_context(monkeypatch, padding_bound(bound))
    assert DEEPSEEK_V2_MOE(SimpleNamespace(), torch.zeros(4, 8)) is FallbackReason.OUT_OF_CONTRACT
    assert moe_checks == ([] if masked else [True])


def test_a_deepseek_v2_moe_whose_output_sum_is_left_stays_on_sglang(moe_checks):
    """sglang 0.5.23's leave_output_sum: a later step sums the experts' output, the op's sum."""
    assert (
        DEEPSEEK_V2_MOE(SimpleNamespace(), torch.zeros(4, 8), leave_output_sum=True)
        is FallbackReason.OUT_OF_CONTRACT
    )
    assert moe_checks == []


@pytest.mark.parametrize(
    ("context", "masked"),
    [
        (padding_bound(None), False),
        (padding_bound(torch.tensor([3])), True),
        # 0.5.22's ForwardContext holds only the attention backend, and its top-k masks no rows
        (SimpleNamespace(attn_backend=None), False),
    ],
    ids=["no_padding", "padded_rows", "sglang_0_5_22"],
)
def test_a_qwen3_moe_whose_padded_rows_sglang_masks_stays_on_sglang(monkeypatch, context, masked):
    """sglang 0.5.23's top-k masks padded rows by the forward context's bound, a bound 0.5.22's
    Qwen3-MoE forward_normal never passed it."""
    reached = []
    monkeypatch.setattr(qwen3_moe.moe_blocks, "runtime_falls_back", lambda: reached.append(True) or True)
    monkeypatch.setattr(qwen3_moe, "qwen3_moe_fp8_moe", lambda **_: pytest.fail("an op was asked"))
    forward_context(monkeypatch, context)
    assert QWEN3_MOE(SimpleNamespace(), torch.zeros(4, 8)) is FallbackReason.OUT_OF_CONTRACT
    assert reached == ([] if masked else [True])


@pytest.mark.parametrize("api", [qwen3_5, qwen3_next], ids=["qwen3_5", "qwen3_next"])
def test_a_dp_relabeled_decode_stays_on_sglang(api):
    """sglang (since 0.5.23) relabels a decode batch a one-token extend under DP attention."""
    batch = SimpleNamespace(forward_mode="extend", logical_forward_mode="decode")
    assert GDN[api](SimpleNamespace(), torch.zeros(4, 8), batch) is FallbackReason.OUT_OF_CONTRACT


def test_a_dcp_value_projection_takes_the_replicas_rows_v_first(monkeypatch):
    """sglang holds a DCP replica (heads, 512, v) contiguous; the op takes its rows v first, a copy made once."""
    asked = []

    class Op:
        def __call__(self, **operands):
            asked.append(operands)
            return "projected"

        def fallback_reason(self, **operands):
            probed.append(operands["w_vc"])
            return None

    probed = []
    monkeypatch.setattr(forward_mla_rocm, "mla_v_project", Op())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    attn = SimpleNamespace(w_vc_qrep=torch.randn(3, 512, 32, dtype=torch.bfloat16))
    partials = torch.zeros(4, 3, 512, dtype=torch.bfloat16)
    assert [DCP_V_PROJECT(attn, partials) for _ in range(3)] == ["projected"] * 3
    rows = asked[0]["w_vc"]
    assert all(call["w_vc"] is rows and call["attn_output"] is partials for call in asked)
    assert rows.is_contiguous() and torch.equal(rows, attn.w_vc_qrep.transpose(1, 2))
    # the probe before the copy: the replica itself, viewed (heads, v, 512), nothing allocated
    (probe,) = probed
    assert probe.shape == (3, 32, 512) and probe.data_ptr() == attn.w_vc_qrep.data_ptr()


def test_a_dcp_value_projection_first_seen_in_a_graph_capture_is_not_warmed(monkeypatch):
    """The replica's rows are not copied inside a CUDA graph capture: a projection first asked there stays on
    sglang, not warmed."""
    monkeypatch.setattr(forward_mla_rocm, "mla_v_project", SimpleNamespace(fallback_reason=lambda **_: None))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    attn = SimpleNamespace(w_vc_qrep=torch.randn(3, 512, 32, dtype=torch.bfloat16))
    partials = torch.zeros(4, 3, 512, dtype=torch.bfloat16)
    assert DCP_V_PROJECT(attn, partials) is FallbackReason.NOT_WARMED


@pytest.mark.parametrize(
    "replica",
    [
        torch.zeros(3, 512, 32),
        torch.zeros(3 * 512, 32, dtype=torch.bfloat16),
        torch.zeros(3, 32, 512, dtype=torch.bfloat16).transpose(1, 2),
    ],
    ids=["not_bf16", "two_dimensional", "not_contiguous"],
)
def test_a_dcp_value_projection_off_a_replica_sglang_does_not_gather_stays_on_sglang(monkeypatch, replica):
    """Only the contiguous bf16 (heads, 512, v) replica sglang gathers is the op's: any other is declined before the
    op is probed or a copy made."""
    probed = []
    monkeypatch.setattr(forward_mla_rocm, "mla_v_project", SimpleNamespace(fallback_reason=probed.append))
    attn = SimpleNamespace(w_vc_qrep=replica)
    assert DCP_V_PROJECT(attn, torch.zeros(4, 3, 512, dtype=torch.bfloat16)) is FallbackReason.OUT_OF_CONTRACT
    assert not probed


def test_a_dcp_value_projection_the_op_declines_keeps_no_copy(monkeypatch):
    """A call the op declines returns its reason and keeps nothing, so the next call probes again; once the op
    accepts, the replica's rows are copied, kept and handed to it."""
    reasons = [FallbackReason.OUT_OF_CONTRACT, None]
    asked, probed = [], []

    class Op:
        def __call__(self, **operands):
            asked.append(operands)
            return "projected"

        def fallback_reason(self, **operands):
            probed.append(operands)
            return reasons.pop(0)

    monkeypatch.setattr(forward_mla_rocm, "mla_v_project", Op())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    attn = SimpleNamespace(w_vc_qrep=torch.randn(3, 512, 32, dtype=torch.bfloat16))
    partials = torch.zeros(4, 3, 512, dtype=torch.bfloat16)
    assert DCP_V_PROJECT(attn, partials) is FallbackReason.OUT_OF_CONTRACT
    assert not asked
    assert [DCP_V_PROJECT(attn, partials) for _ in range(2)] == ["projected"] * 2
    assert len(probed) == 2 and asked[0]["w_vc"] is asked[1]["w_vc"]
    assert torch.equal(asked[0]["w_vc"], attn.w_vc_qrep.transpose(1, 2))


def plain_linear(kind, **changed):
    """A bf16 linear as sglang builds a Qwen2-MoE block's router: a ``kind`` on the unquantized method, no bias."""
    layer = type(kind, (), {})()
    layer.weight, layer.bias, layer.quant_method = (
        torch.zeros(1),
        None,
        type("UnquantizedLinearMethod", (), {})(),
    )
    vars(layer).update(changed)
    return layer


def mxfp4_block(monkeypatch, **loaded):
    """A Qwen2-MoE block of MXFP4 experts as sglang 0.5.23 builds it at TP1 (the router a ReplicatedLinear, the
    shared expert's gate a torch.nn.Linear, neither with a bias), outside a forward that masks padded rows; the
    checks of its top-k and experts pass."""
    module = ModuleType("sglang.srt.runtime_context")
    module.get_parallel = lambda: SimpleNamespace(moe_ep_size=1)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    forward_context(monkeypatch, padding_bound(None))
    for check in ("runtime_falls_back", "topk_falls_back", "experts_fall_back", "in_breakable_cuda_graph"):
        monkeypatch.setattr(qwen2_moe.moe_blocks, check, lambda *args, **kwargs: False)
    weight = torch.zeros(1)
    experts = SimpleNamespace(
        scheme=type("QuarkW4A4MXFp4MoE", (), {})(),
        w13_weight=weight,
        w13_weight_scale=weight,
        w2_weight=weight,
        w2_weight_scale=weight,
        **loaded,
    )
    return SimpleNamespace(
        experts=experts,
        topk=SimpleNamespace(topk_config=SimpleNamespace(top_k=10)),
        gate=plain_linear("ReplicatedLinear"),
        shared_expert_gate=torch.nn.Linear(8, 1, bias=False),
        num_fused_shared_experts=1,
    )


@pytest.mark.parametrize(
    ("loaded", "pad"), [({}, 0), ({"intermediate_pad": None}, 0), ({"intermediate_pad": 128}, 128)]
)
def test_mxfp4_router_experts_take_the_padding_sglangs_loader_added(monkeypatch, loaded, pad):
    """sglang 0.5.23's Quark MXFP4 loader pads the experts' intermediate size to aiter's alignment
    and keeps the pad on the experts, for aiter to skip; experts loaded without one have none."""
    block = mxfp4_block(monkeypatch, **loaded)
    calls = []
    monkeypatch.setattr(qwen2_moe, "qwen2_moe_mxfp4_router_experts", lambda **call: calls.append(call))
    QWEN2_ROUTER_EXPERTS(block, torch.zeros(4, 8))
    (call,) = calls
    assert call["intermediate_pad"] == pad and call["topk"] == 10


K31_SHARED_INTER, K31_EXPERTS, K31_LATENT, K31_TOPK = 4, 6, 5, 16


@pytest.fixture
def k31_moe(monkeypatch):
    """sglang 1.0.0's modules Kimi-K3.1's MoE front and route_radix4 routes read, route_radix4 covering the
    call, and the front op recording its calls in ``asked``; ``declines`` names the ops that decline, ``covered``
    and ``runtime`` are what route_radix4.covered() and moe_blocks.runtime_falls_back() answer."""
    state = SimpleNamespace(asked=[], declines=set(), covered=True, runtime=False)
    radix4 = ModuleType("sglang.kernels.ops.moe.moe_route_radix4")
    radix4.available = lambda: True
    radix4.covered = lambda *args: state.covered
    moe_ops = ModuleType("sglang.kernels.ops.moe")
    moe_ops.moe_route_radix4 = radix4
    topk = ModuleType("sglang.srt.layers.moe.topk")
    topk.envs = SimpleNamespace(
        SGLANG_K3_RADIX4_TOPK=SimpleNamespace(get=lambda: True),
        SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK=SimpleNamespace(get=lambda: False),
    )
    moe_layers = ModuleType("sglang.srt.layers.moe")
    moe_layers.topk = topk
    for module in (radix4, moe_ops, topk, moe_layers):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    sglang = SimpleNamespace(topk_uses_aiter=True)
    monkeypatch.setattr(kimi_k3, "sglang_kimi_k3", lambda: sglang)
    monkeypatch.setattr(kimi_k3, "moe_layer", lambda moe: moe.routes_read)
    monkeypatch.setattr(kimi_k3.moe_blocks, "runtime_falls_back", lambda: state.runtime)

    def op(name, first):
        def call(**arguments):
            state.asked.append(name)
            if name in state.declines:
                return FallbackReason.NO_WORKLOAD
            return (
                arguments[first],
                arguments["routed_input"],
                arguments["topk_weights"],
                arguments["topk_ids"],
            )

        return call

    monkeypatch.setattr(kimi_k3, "kimi_k3_moe_front_shared", op("front_shared", "shared_out"))
    return state


def k31_moe_call(rows, **changes):
    """Kimi-K3.1's MoE and what sglang hands _forward_shared_casting_routed: the SiTU's and the routed input's
    columns of one fp32 front output, and the shared output; ``changes`` replace what the route reads."""
    front = torch.zeros(rows, 2 * K31_SHARED_INTER + K31_EXPERTS + K31_LATENT)
    gate_up, router, routed_input = front.split([2 * K31_SHARED_INTER, K31_EXPERTS, K31_LATENT], dim=1)
    config = SimpleNamespace(
        use_grouped_topk=True,
        num_expert_group=1,
        topk_group=1,
        custom_routing_function=None,
        scoring_func="sigmoid",
        correction_bias=changes.pop("bias", torch.zeros(K31_EXPERTS)),
        renormalize=True,
        num_fused_shared_experts=0,
        routed_scaling_factor=None,
        apply_routed_scaling_factor_on_output=False,
        top_k=K31_TOPK,
    )
    activation = type(changes.pop("activation", "SituAndMul"), (), {"beta": 4.0, "linear_beta": 25.0})()
    moe = SimpleNamespace(
        shared_experts=SimpleNamespace(act_fn=activation, down_proj=SimpleNamespace(weight=torch.zeros(1))),
        topk=SimpleNamespace(topk_config=config, waterfill_balancer=None, enable_waterfill=False),
        experts=SimpleNamespace(num_experts=K31_EXPERTS),
        # what the route reads of the layer through kimi_k3.moe_layer
        routes_read=SimpleNamespace(route_quant_fuse_eligible=False),
    )
    views = {"gate_up": gate_up, "routed_input": routed_input, **changes}
    shared_output = torch.zeros(rows, 7, dtype=torch.bfloat16)
    return moe, router, (views["gate_up"], shared_output, views["routed_input"])


def test_a_kimi_k31_moe_front_is_one_op_whose_routing_goes_to_route_radix4_once(k31_moe):
    """Up to 256 tokens the SiTU, the cast, the routing and the shared down projection are one op, whose
    routing goes to the route_radix4 call sglang makes next on the router columns, once: a later call is
    sglang's."""
    rows = 240  # Kimi-K3.1's largest decode batch
    moe, router, call = k31_moe_call(rows)
    routed = K31_MOE_FRONT(moe, *call)
    assert routed.shape == (rows, K31_LATENT) and routed.dtype == torch.bfloat16
    assert k31_moe.asked == ["front_shared"]
    bias = moe.topk.topk_config.correction_bias
    weights, ids = ROUTE_RADIX4(router, bias, K31_TOPK, True, 1.0)
    assert weights.shape == ids.shape == (rows, K31_TOPK) and moe_topk.staged_routing_taken()
    assert ROUTE_RADIX4(router, bias, K31_TOPK, True, 1.0) is FallbackReason.OUT_OF_CONTRACT
    assert k31_moe.asked == ["front_shared"]


@pytest.mark.parametrize(
    ("rows", "declines", "asked", "reason"),
    [
        (8, {"front_shared"}, ["front_shared"], FallbackReason.NO_WORKLOAD),
        (260, set(), [], FallbackReason.OUT_OF_CONTRACT),
    ],
    ids=["the_op_declines", "past_256_tokens"],
)
def test_a_kimi_k31_moe_front_the_op_does_not_take_stays_on_sglang_and_stages_no_routing(
    k31_moe, rows, declines, asked, reason
):
    """Where the op declines, or past the 256 tokens it is asked for, the call is sglang's and no routing waits
    for route_radix4, whose call is then sglang's too."""
    k31_moe.declines = declines
    moe, router, call = k31_moe_call(rows)
    assert K31_MOE_FRONT(moe, *call) is reason
    bias = moe.topk.topk_config.correction_bias
    assert ROUTE_RADIX4(router, bias, K31_TOPK, True, 1.0) is FallbackReason.OUT_OF_CONTRACT
    assert k31_moe.asked == asked


@pytest.mark.parametrize(
    "changes",
    [
        {"runtime": True},
        {"covered": False},
        {"activation": "SiluAndMul"},
        {"bias": torch.zeros(K31_EXPERTS, dtype=torch.bfloat16)},
        {"routed_input": torch.zeros(8, K31_LATENT)},
        {"gate_up": torch.zeros(8, 2 * K31_SHARED_INTER, dtype=torch.bfloat16)},
        {"gate_up": torch.zeros(8, 2 * K31_SHARED_INTER + 1)[:, 1:]},
    ],
    ids=[
        *("sglangs_graph_mode_or_config", "route_radix4_not_covering", "not_situ"),
        *("bf16_bias", "routed_input_of_another_tensor", "bf16_front", "gate_up_of_another_tensor"),
    ],
)
def test_a_kimi_k31_moe_front_sglang_runs_another_way_stays_on_sglang(k31_moe, changes):
    """The route serves the layer sglang routes through route_radix4 off one fp32 front output; a graph mode
    or config that keeps MoE calls on sglang, another router or activation, and views that are not one front
    output's columns stay on sglang, no op asked."""
    k31_moe.runtime, k31_moe.covered = changes.pop("runtime", False), changes.pop("covered", True)
    moe, _, call = k31_moe_call(8, **changes)
    assert K31_MOE_FRONT(moe, *call) is FallbackReason.OUT_OF_CONTRACT
    assert k31_moe.asked == []


def aiter_router():
    """sglang routes through aiter's biased_grouped_topk, not route_radix4: Kimi-K3's recipe."""
    envs = sys.modules["sglang.srt.layers.moe.topk"].envs
    envs.SGLANG_K3_RADIX4_TOPK = SimpleNamespace(get=lambda: False)


def test_a_routing_for_route_radix4_passes_aiters_top_k_by(k31_moe):
    """biased_grouped_topk is what calls route_radix4: it leaves route_radix4's routing to that call."""
    moe, router, call = k31_moe_call(240)
    K31_MOE_FRONT(moe, *call)
    bias = moe.topk.topk_config.correction_bias
    assert BIASED_TOPK(torch.zeros(240, 4), router, bias, K31_TOPK, True) is FallbackReason.OUT_OF_CONTRACT
    weights, _ = ROUTE_RADIX4(router, bias, K31_TOPK, True, 1.0)
    assert weights.shape == (240, K31_TOPK) and moe_topk.staged_routing_taken()


def test_a_moe_front_after_the_front_gemm_leaves_aiters_top_k_to_sglang(k31_moe):
    """Where sglang's top-k is aiter's, the op after the front GEMM is not asked: the whole front is one launch
    there (the fused front), or sglang's."""
    aiter_router()
    moe, _, call = k31_moe_call(64)
    assert K31_MOE_FRONT(moe, *call) is FallbackReason.OUT_OF_CONTRACT
    assert k31_moe.asked == []


class MlaAttention:
    """A Kimi-K3 MLA attention stand-in: the gate input and gate stream sglang's forward sets on it."""


def test_an_mla_attention_gates_once_by_the_gate_its_front_handed():
    """The output gate the layer's MLA front handed with its query is the gate the attention's o_proj wrapper takes:
    that tensor, once. A second call, another gate input or another attention gets sglang's g_proj."""
    attention, other, gate = MlaAttention(), MlaAttention(), torch.ones(8, 16)
    kimi_k3.hand_mla_front(attention, torch.zeros(8, 3, 5), gate)
    assert MLA_OUTPUT_GATE(other, gate) is FallbackReason.OUT_OF_CONTRACT
    assert MLA_OUTPUT_GATE(attention, gate) is gate
    assert MLA_OUTPUT_GATE(attention, gate) is FallbackReason.OUT_OF_CONTRACT
    kimi_k3.hand_mla_front(attention, torch.zeros(8, 3, 5), gate)
    assert MLA_OUTPUT_GATE(attention, torch.ones(8, 16)) is FallbackReason.OUT_OF_CONTRACT


class AiterBackend:
    """An aiter attention backend stand-in: a DCP target verify's metadata on the asm cp round-robin kernel."""

    def __init__(self):
        self.forward_metadata = SimpleNamespace(use_asm_cprr_verify=True, local_kv_lens=torch.ones(8))


def test_a_dcp_target_verify_masks_its_empty_shards_where_no_exchange_takes_them():
    """The backend's DCP target verify stays sglang's, its masking of the empty shards included, on any call the
    Kimi-K3 verify tail has not handed to kimi_k3_dcp_verify_exchange (which masks them as it pushes them)."""
    assert (
        DCP_VERIFY(AiterBackend(), torch.zeros(8, 128, 576), None, None, None)
        is FallbackReason.OUT_OF_CONTRACT
    )


def stand_in_modules(monkeypatch, modules):
    """sglang's modules by name, each holding the attributes given."""
    for name, attrs in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)


MLA_ABSORB_CORE = ROUTES["sglang.srt.models.kimi_k3.KimiK3MLAAttention.forward_absorb_rocm_core"]


class AbsorbedMla:
    """A Kimi-K3 MLA attention stand-in on the absorbed core's plain branch: aiter's backend, no DCP, bf16 weights,
    an output gate pending; sglang 1.0.0's gfx1250 fused rope as ``fused_rope``."""

    def __init__(self, fused_rope):
        self.current_attention_backend, self.dcp_size, self.next_skip_topk = "aiter", 1, None
        self.use_deep_gemm_bmm, self.w_scale, self.use_output_gate = False, None, True
        self.num_local_heads, self.kv_lora_rank, self.w_vc = 2, 4, torch.zeros(2, 4, 3)
        self.o_proj = SimpleNamespace(weight=torch.zeros(6, 6, dtype=torch.bfloat16))
        self._gate_hidden_states = torch.ones(5, 8)
        self._fused_rope = fused_rope

    def is_dcp_mla_decode_phase(self, forward_batch):
        return False

    def _skip_rope_for_aiter_fused_mla(self):
        return False

    def _fuse_rope_for_gfx1250_mla(self, forward_batch):
        return self._fused_rope


def test_an_absorbed_mla_core_whose_rope_sglang_fuses_into_its_kv_write_stays_on_sglang(monkeypatch):
    """sglang 1.0.0 on gfx1250 skips the rope in prepare and applies it in the core with the KV write: the query the
    core gets has no rope yet."""
    attention = "sglang.srt.models.deepseek_common.attention_forward_methods"
    stand_in_modules(
        monkeypatch,
        {
            f"{attention}.forward_mla_rocm": {
                "_SGLANG_EXPERIMENTAL_LORA_OPTI": False,
                "is_kv_b_lora_active": lambda attn: False,
                "is_in_tc_piecewise_cuda_graph": lambda: False,
            },
            "sglang.srt.models.deepseek_common.utils": {
                "FORWARD_ABSORB_CORE_ATTENTION_BACKENDS": ("trtllm_mla",)
            },
        },
    )
    stand_in_modules(
        monkeypatch, {attention: {"forward_mla_rocm": sys.modules[f"{attention}.forward_mla_rocm"]}}
    )
    asked = SimpleNamespace(fallback_reason=lambda **_: pytest.fail("an op was asked"))
    monkeypatch.setattr(kimi_k3, "kimi_k3_mla_vc_output_gate", asked)
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_target_verify=lambda: False, is_decode=lambda: True)
    )
    q_nope, q_pe = torch.zeros(5, 2, 4), torch.zeros(5, 2, 1)
    core = (q_pe, torch.zeros(5, 1, 1), q_nope, torch.zeros(5, 1, 4), batch, None, None, None, None)
    assert MLA_ABSORB_CORE(AbsorbedMla(fused_rope=True), *core) is FallbackReason.OUT_OF_CONTRACT


def laid_out(values, layout):
    """``values`` as a dense tensor, a dense one whose data starts 8 bytes off a 16-byte boundary ("misaligned"),
    or the leading columns of wider rows ("padded")."""
    if layout == "dense":
        return values.clone()
    if layout == "padded":
        rows, width = values.shape
        buffer = torch.zeros(rows, width + 4, dtype=values.dtype)
        buffer[:, :width] = values
        return buffer[:, :width]
    buffer = torch.zeros(values.numel() + 4, dtype=values.dtype)
    buffer[4:] = values.flatten()
    return buffer[4:].view(values.shape)


class OutputGateOp:
    """kimi_k3_mla_vc_output_gate stand-in with the op's storage rule: dense tensors at 16-byte aligned data."""

    def __init__(self):
        self.served = 0

    def fallback_reason(self, *, latent, vc_weight, gate):
        takes = all(t.is_contiguous() and t.data_ptr() % 16 == 0 for t in (latent, gate))
        return None if takes else FallbackReason.OUT_OF_CONTRACT

    def __call__(self, *, latent, vc_weight, gate):
        reason = self.fallback_reason(latent=latent, vc_weight=vc_weight, gate=gate)
        if reason is not None:
            return reason
        self.served += 1
        return torch.einsum("thk,hvk->thv", latent, vc_weight).flatten(1) * torch.sigmoid(gate)


class GatedMla(AbsorbedMla):
    """AbsorbedMla whose plain branch runs: its attention's output and its gate laid out as given, and its o_proj
    applying a pending gate as sglang's wrapper does."""

    def __init__(self, latent_layout, gate_layout):
        super().__init__(fused_rope=False)
        generator = torch.Generator().manual_seed(0)
        draw = lambda *shape: torch.randn(shape, generator=generator).to(torch.bfloat16)
        self.w_vc, self.latent = draw(2, 4, 3), draw(5, 2, 4)
        self.gate, self.gate_inputs = draw(5, 6), []
        self._latent_layout, self._gate_layout = latent_layout, gate_layout

        def o_proj(x):
            if self._gate_hidden_states is not None:
                x = x * torch.sigmoid(self._compute_output_gate(self._gate_hidden_states))
                self._gate_hidden_states = None
            return x, None

        o_proj.weight = torch.zeros(6, 6, dtype=torch.bfloat16)
        self.o_proj = o_proj

    def attn_mqa(self, q, k, k_nope, forward_batch, save_kv_cache):
        return laid_out(self.latent.flatten(1), self._latent_layout)

    def _compute_output_gate(self, hidden_states):
        self.gate_inputs.append(hidden_states)
        return laid_out(self.gate, self._gate_layout)


@pytest.mark.parametrize(
    ("latent_layout", "gate_layout", "served"),
    [("dense", "dense", 1), ("misaligned", "dense", 0), ("dense", "misaligned", 0), ("padded", "dense", 0)],
    ids=["op", "latent off 16 bytes", "gate off 16 bytes", "latent rows padded"],
)
def test_an_absorbed_mla_core_whose_tensors_the_output_gate_op_does_not_take_is_still_sglangs(
    monkeypatch, latent_layout, gate_layout, served
):
    """The op is asked about stand-ins before the attention, whose output and gate need not be laid out as they
    are: the core then gives sglang's value absorption and gate, computed once, and no step fails."""
    attention = "sglang.srt.models.deepseek_common.attention_forward_methods"
    stand_in_modules(
        monkeypatch,
        {
            f"{attention}.forward_mla_rocm": {
                "_SGLANG_EXPERIMENTAL_LORA_OPTI": False,
                "is_kv_b_lora_active": lambda attn: False,
                "is_in_tc_piecewise_cuda_graph": lambda: False,
                "rocm_absorb_v_bmm": lambda attn, latent: torch.einsum(
                    "thk,hkv->thv", latent, attn.w_vc
                ).flatten(1),
            },
            "sglang.srt.models.deepseek_common.utils": {
                "FORWARD_ABSORB_CORE_ATTENTION_BACKENDS": ("trtllm_mla",)
            },
        },
    )
    stand_in_modules(
        monkeypatch, {attention: {"forward_mla_rocm": sys.modules[f"{attention}.forward_mla_rocm"]}}
    )
    op = OutputGateOp()
    monkeypatch.setattr(kimi_k3, "kimi_k3_mla_vc_output_gate", op)
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_target_verify=lambda: False, is_decode=lambda: True)
    )
    attn = GatedMla(latent_layout, gate_layout)
    q_nope, q_pe = torch.zeros(5, 2, 4, dtype=torch.bfloat16), torch.zeros(5, 2, 1, dtype=torch.bfloat16)
    core = (q_pe, q_pe[:, :1], q_nope, q_nope[:, :1], batch, None, None, None, None)
    out = MLA_ABSORB_CORE(attn, *core)
    want = torch.einsum("thk,hkv->thv", attn.latent, attn.w_vc).flatten(1) * torch.sigmoid(attn.gate)
    torch.testing.assert_close(out, want)
    # a gate left pending would be applied again by o_proj
    assert op.served == served and len(attn.gate_inputs) == 1


MLA_PREFILL_CORE = ROUTES["sglang.srt.models.kimi_k3.KimiK3MLAAttention.forward_normal_core"]


class TritonAttnBackend:
    """sglang's triton attention backend stand-in, a plain prefill's metadata; a DFLASH draft's dots in bf16 as
    ``bf16_dot``."""

    def __init__(self, bf16_dot):
        self.enable_deterministic, self.dcp_size, self.draft_bf16_dot = False, 1, bf16_dot
        self.forward_metadata = SimpleNamespace(qo_indptr=torch.tensor([0, 5]))


def test_a_prefill_whose_backend_runs_its_dots_in_bf16_stays_on_sglang(monkeypatch):
    """sglang 1.0.0's DFLASH draft keeps q and the attention's dots in bf16 over its FP8 cache, where the op
    casts them to FP8."""
    backend = TritonAttnBackend(bf16_dot=True)
    stand_in_modules(
        monkeypatch,
        {
            "sglang.srt.lora.deepseek_mla_correction": {"is_kv_b_lora_active": lambda attn: False},
            "sglang.srt.models.deepseek_common.attention_forward_methods.forward_mha": {
                "resolve_attn_backend": lambda forward_batch: backend
            },
        },
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    asked = SimpleNamespace(fallback_reason=lambda **_: pytest.fail("an op was asked"))
    monkeypatch.setattr(kimi_k3, "kimi_k3_mla_prefill_gate", asked)
    attention = SimpleNamespace(
        attn_mha=SimpleNamespace(
            logit_cap=0.0, sliding_window_size=-1, is_cross_attention=False, scaling=1.0
        ),
        num_local_heads=2,
        use_output_gate=True,
        _gate_hidden_states=torch.ones(5, 8),
        o_proj=SimpleNamespace(weight=torch.zeros(6, 6, dtype=torch.bfloat16)),
    )
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_extend_without_speculative=lambda: True),
        extend_seq_lens_cpu=[5],
        extend_prefix_lens_cpu=[0],
    )
    q, k, v = torch.zeros(5, 2, 6), torch.zeros(5, 2, 6), torch.zeros(5, 2, 3)
    assert MLA_PREFILL_CORE(attention, q, k, v, batch) is FallbackReason.OUT_OF_CONTRACT


CPU = torch.device("cpu")


@pytest.fixture
def tail_ranks(monkeypatch):
    """Kimi-K3's MoE tail collectives on this rank, one watched group whose health words are on the CPU, beside the
    other ranks' votes (the TP group's CPU all-reduce takes the max of them all): this rank's group and the others'
    votes."""
    others = [0]

    def all_reduce(vote, op, group):
        assert group == "tp cpu group" and op == torch.distributed.ReduceOp.MAX
        vote.copy_(torch.clamp(vote, min=max(others)))

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    monkeypatch.setattr(failstop, "WATCHES", {})
    group = SimpleNamespace(health=torch.zeros(4, dtype=torch.int32))
    failstop.watch(group, CPU)
    return group, others


def test_kimi_k3_s_tail_collectives_run_on_while_no_rank_s_wait_gave_up(tail_ranks):
    for _ in range(3):
        failstop.check(CPU, "tp cpu group")


def test_kimi_k3_s_tail_collectives_stop_the_rank_whose_wait_gave_up_a_call_on(tail_ranks):
    """The rank's give-up word, copied behind a call's launches, is voted on at the next call."""
    group, _ = tail_ranks
    group.health[0] = 1
    failstop.check(CPU, "tp cpu group")
    with pytest.raises(RuntimeError, match="health\\[0\\] is set"):
        failstop.check(CPU, "tp cpu group")


def test_kimi_k3_s_tail_collectives_stop_every_rank_where_another_rank_s_wait_gave_up(tail_ranks):
    """A rank whose own wait did not give up raises at the same call as the rank whose wait did: alone, it would wait
    in its next collective for the stopped one."""
    _, others = tail_ranks
    failstop.check(CPU, "tp cpu group")
    others.append(1)
    with pytest.raises(RuntimeError, match="stopping every rank"):
        failstop.check(CPU, "tp cpu group")


def test_kimi_k3_s_tail_collectives_without_a_watched_group_vote_on_nothing(monkeypatch):
    monkeypatch.setattr(failstop, "WATCHES", {})
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *_, **__: pytest.fail("a vote was taken"))
    failstop.check(CPU, "tp cpu group")


# sglang 1.0.0's KimiK3MoE runs _forward_fused_hip on gfx950, _forward_fused elsewhere
KIMI_K3_MOES = {
    target: ROUTES[f"sglang.srt.models.kimi_k3.KimiK3MoE.{target}"]
    for target in ("_forward_fused", "_forward_fused_hip")
}
# a block of the fp32 front (its SiTU launch casts the routed input), which the HIP route hands its fused front
K3_FUSED_FORWARD = KIMI_K3_MOES["_forward_fused_hip"]
# shrunk: the latent and hidden widths, and the rows from which the tail runs on a rank's eighth of them
LATENT, HIDDEN, ROWS_MIN, ROWS_MAX = 4, 6, 8, 32


class Collective:
    """kimi_k3_reduce_scatter or kimi_k3_all_gather as the route sees it: served by ``package`` (or declined, a
    FallbackReason), its calls recorded; a call writes its outputs as one rank's share of a TP8 group would."""

    def __init__(self, name, package):
        self.__name__, self.package, self.calls, self.asked = name, package, [], 0

    def serving(self, **call):
        self.asked += 1
        if isinstance(self.package, FallbackReason):
            return self.package
        return SimpleNamespace(misc={"module_name": f"{self.package}.kernel"})

    def __call__(self, **call):
        self.calls.append(call)
        if "latent_out" in call:
            rows = call["latent_out"].shape[0]
            call["latent_out"].copy_(call["latent"][:rows])
            call["shared_out"].copy_(call["shared"][:rows])
        else:
            call["out"].copy_(call["inp"].repeat(8, 1))


@pytest.fixture
def k3_tail(monkeypatch):
    """Kimi-K3's MoE on sglang 1.0.0 stand-ins, TP8 on rank 0, the latent-MoE op serving (latent sums 1, shared
    2): the collectives, the other ranks' verdicts and set-ups (``others``), and the calls sglang's all-reduce
    took."""
    tp = SimpleNamespace(
        world_size=8, rank_in_group=0, cpu_group="tp cpu group", device_group="tp device group"
    )
    parallel = SimpleNamespace(tp_size=8, moe_ep_size=1, tp_group=tp)
    modules = {
        "sglang.srt.runtime_context": {"get_parallel": lambda: parallel},
        "sglang.srt.layers.communication": {"k3_ar_fusion": SimpleNamespace(enabled=lambda: False)},
        "sglang.srt.models.kimi_k3": {
            "use_symmetric_memory": lambda *_, **__: contextlib.nullcontext(),
            "get_parallel": lambda: parallel,
            "is_allocation_symmetric": lambda: False,
            "_add3": lambda up, shared, prefix, prefetch_bc: up + shared,
        },
        "sglang.srt.models.kimi_k3_amd.moe": {"_UP_PROJ_COLUMN_SPLIT_MIN_TOKENS": 2048},
    }
    for name, attrs in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, module)
    models = ModuleType("sglang.srt.models")
    models.kimi_k3 = sys.modules["sglang.srt.models.kimi_k3"]
    models.kimi_k3_amd = ModuleType("sglang.srt.models.kimi_k3_amd")
    models.kimi_k3_amd.moe = sys.modules["sglang.srt.models.kimi_k3_amd.moe"]
    monkeypatch.setitem(sys.modules, models.__name__, models)
    monkeypatch.setitem(sys.modules, models.kimi_k3_amd.__name__, models.kimi_k3_amd)
    monkeypatch.setattr(kimi_k3, "sglang_version", lambda: "1.0.0")
    # an eager block: no graph is being captured
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(kimi_k3.moe_blocks, "runtime_falls_back", lambda: False)
    monkeypatch.setattr(kimi_k3, "latent_moe_falls_back", lambda moe: False)
    monkeypatch.setattr(kimi_k3, "TAIL_ROWS_MIN", ROWS_MIN)
    monkeypatch.setattr(kimi_k3, "TAIL_ROWS_MAX", ROWS_MAX)
    monkeypatch.setattr(kimi_k3, "TAIL_OPS", {})
    monkeypatch.setattr(kimi_k3, "TAIL_GROUPS", {})
    monkeypatch.setattr(failstop, "WATCHES", {})

    def latent_moe(latent, shared, **_):
        latent.fill_(1)
        shared.fill_(2)

    monkeypatch.setattr(kimi_k3, "kimi_k3_latent_moe", latent_moe)
    ops = SimpleNamespace(
        rs=Collective("kimi_k3_reduce_scatter", "rs_pkg"), ag=Collective("kimi_k3_all_gather", "ag_pkg")
    )
    monkeypatch.setattr(kimi_k3, "kimi_k3_reduce_scatter", ops.rs)
    monkeypatch.setattr(kimi_k3, "kimi_k3_all_gather", ops.ag)
    others = SimpleNamespace(verdict=None, set_up=True)

    def all_gather_object(out, obj, group):
        assert group == "tp cpu group"
        other = obj if isinstance(obj, bool) or others.verdict is None else others.verdict
        out[:] = [obj] + [others.set_up if isinstance(obj, bool) else other] * (len(out) - 1)

    monkeypatch.setattr(torch.distributed, "all_gather_object", all_gather_object)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda *_, **__: None)
    ops.set_up = []
    for package in ("rs_pkg", "ag_pkg"):
        runtime = ModuleType(f"{package}.runtime")
        runtime.setup = lambda *args, package=package: (
            ops.set_up.append(package)
            or SimpleNamespace(health=torch.zeros(4, dtype=torch.int32), wait_seconds=10)
        )
        monkeypatch.setitem(sys.modules, runtime.__name__, runtime)
    ops.others, ops.all_reduced, ops.row_tails = others, [], []
    return ops


@pytest.fixture(params=KIMI_K3_MOES.values(), ids=KIMI_K3_MOES.keys())
def k3_moe_route(request):
    return request.param


def k3_moe(ops, row_stream=False, a8w4_from=None):
    """Kimi-K3's MoE block as the route reads it: the latent norm the identity, the up projection a sum over the
    latent width into every hidden column; sglang's all-reduce recorded. On gfx950, sglang's row-sharded tail (from
    blocks of ROWS_MIN rows that hold a residual) records its calls, ``row_stream`` whether it leaves the stream on a
    rank's rows; no column-split tail, no next attention's read, no fused latent tail. ``a8w4_from``: a block of
    the fp32 front whose experts are sglang's own A8W4 from that many rows."""

    class UnquantizedLinearMethod:
        pass

    def up_proj(x):
        return x.sum(-1, keepdim=True).expand(-1, HIDDEN).contiguous(), None

    up_proj.quant_method = UnquantizedLinearMethod()
    weight = torch.zeros(1)
    return SimpleNamespace(
        moe_hidden_size=LATENT,
        shared_experts=SimpleNamespace(down_proj=SimpleNamespace(weight=weight)),
        routed_expert_norm=object(),
        routed_expert_up_proj=up_proj,
        experts=SimpleNamespace(
            w13_weight=weight, w13_weight_scale=weight, w2_weight=weight, w2_weight_scale=weight
        ),
        gate=SimpleNamespace(e_score_correction_bias=weight),
        topk=SimpleNamespace(topk_config=SimpleNamespace(top_k=2)),
        _front_w=weight,
        _latent_norm=lambda x: x,
        _reduce_latent_and_shared=lambda buf: ops.all_reduced.append(buf.numel()) or buf,
        tp_size=8,
        _row_stream=row_stream,
        _row_sharded_tail_eligible=lambda rows, has_prefix: rows >= ROWS_MIN and has_prefix,
        _row_sharded_tail=lambda *call: ops.row_tails.append(call) or "sglang's row tail",
        _prefill_up_proj_cols=None,
        next_attn_read=None,
        _fused_latent_tail_eligible=False,
        # the bf16 front's (sglang's class default; the fp32 front sets it in post-load)
        _defer_routed_cast_eligible=a8w4_from is not None,
        _a8w4_moe_min_tokens=a8w4_from,
    )


def test_kimi_k3_s_moe_tail_on_rows_pads_a_block_and_keeps_its_rows(k3_tail, k3_moe_route):
    """13 rows run as 16, the three pad rows zero into the reduce-scatter, the gathered block cut back to 13."""
    out = k3_moe_route(k3_moe(k3_tail), torch.zeros(13, HIDDEN, dtype=torch.bfloat16), prefix_sum=None)
    (rs,) = k3_tail.rs.calls
    assert rs["latent"].shape == (16, LATENT) and rs["codec"] == "int8" and rs["tp_size"] == 8
    assert rs["latent"][:13].eq(1).all() and rs["latent"][13:].eq(0).all() and rs["shared"][13:].eq(0).all()
    assert out.shape == (13, HIDDEN) and out.eq(LATENT + 2).all()
    assert k3_tail.set_up == ["rs_pkg", "ag_pkg"] and k3_tail.all_reduced == []


@pytest.mark.parametrize("rows", [ROWS_MIN - 1, ROWS_MAX + 1], ids=["below the floor", "above the cap"])
def test_kimi_k3_s_moe_outside_the_tail_s_rows_takes_sglang_s_all_reduce(k3_tail, k3_moe_route, rows):
    out = k3_moe_route(k3_moe(k3_tail), torch.zeros(rows, HIDDEN, dtype=torch.bfloat16), prefix_sum=None)
    assert out.shape == (rows, HIDDEN) and k3_tail.all_reduced == [rows * (LATENT + HIDDEN)]
    assert k3_tail.rs.asked == 0 and k3_tail.rs.calls == []


def test_kimi_k3_s_moe_under_sglang_s_runtime_guard_stays_on_sglang(k3_tail, k3_moe_route, monkeypatch):
    """Deterministic inference, piecewise graphs and the like keep the block on sglang, its rows as well."""
    monkeypatch.setattr(kimi_k3.moe_blocks, "runtime_falls_back", lambda: True)
    block = torch.zeros(16, HIDDEN, dtype=torch.bfloat16)
    assert k3_moe_route(k3_moe(k3_tail), block, prefix_sum=None) is FallbackReason.OUT_OF_CONTRACT
    assert k3_tail.rs.asked == 0


def test_kimi_k3_s_fp32_front_block_the_fused_front_hands_back_takes_the_tail_on_rows(k3_tail):
    """A block of the fp32 front that the fused front does not take (here rows sglang's own A8W4 experts take)
    still runs the tail on this rank's rows."""
    moe = k3_moe(k3_tail, a8w4_from=ROWS_MIN)
    out = K3_FUSED_FORWARD(moe, torch.zeros(13, HIDDEN, dtype=torch.bfloat16), prefix_sum=None)
    (rs,) = k3_tail.rs.calls
    assert rs["latent"].shape == (16, LATENT) and rs["latent"][:13].eq(1).all()
    assert out.shape == (13, HIDDEN) and out.eq(LATENT + 2).all() and k3_tail.all_reduced == []


@pytest.mark.parametrize(
    ("changes", "asks"),
    [
        ({}, True),
        ({"out": torch.zeros(4, 8)}, False),
        ({"out_dtype": torch.bfloat16}, False),
        ({"x": torch.zeros(4, 16)}, False),
        ({"cutedsl": True}, False),
        ({"runtime_guard": True}, False),
    ],
    ids=[
        "fp32_front",
        "output_given",
        "bf16_output",
        "fp32_input",
        "cutedsl_backend",
        "runtime_guard",
    ],
)
def test_a_kimi_k31_front_gemm_other_than_bf16_to_a_new_fp32_output_stays_on_sglang(
    monkeypatch, changes, asks
):
    """The op is Kimi-K3.1's MoE front, bf16 operands to an fp32 output the GEMM allocates; a bf16 output, an
    output given (the shared experts' down projection), the cutedsl backend and sglang's MoE runtime guard
    (deterministic inference among it) are sglang's."""
    unquant = ModuleType("sglang.srt.layers.quantization.unquant")
    backend = SimpleNamespace(is_cutedsl=lambda: changes.get("cutedsl", False))
    unquant.get_bf16_gemm_backend = lambda: backend
    monkeypatch.setitem(sys.modules, unquant.__name__, unquant)
    monkeypatch.setattr(kimi_k3.moe_blocks, "runtime_falls_back", lambda: changes.get("runtime_guard", False))
    asked = []
    monkeypatch.setattr(kimi_k3, "kimi_k3_moe_front_gemm", lambda **call: asked.append(call) or "front")
    call = {
        "x": torch.zeros(4, 16, dtype=torch.bfloat16),
        "weight": torch.zeros(8, 16, dtype=torch.bfloat16),
        "out": None,
        "out_dtype": torch.float32,
        **{name: value for name, value in changes.items() if name not in ("cutedsl", "runtime_guard")},
    }
    out = K31_FRONT_GEMM(**call)
    if asks:
        assert out == "front" and asked == [
            {"x": call["x"], "weight": call["weight"], "out_dtype": torch.float32}
        ]
    else:
        assert out is FallbackReason.OUT_OF_CONTRACT and asked == []


# ------------------------------------------------------- kimi_k3_moe_fused_front: Kimi-K3.1's MoE front as one op

FRONT_HIDDEN, FRONT_LATENT, EXPERTS, SHARED = 7168, 3584, 896, 768
BF16 = torch.bfloat16


class FrontOp:
    """kimi_k3_moe_fused_front's stand-in: its dispatcher takes 15 to 105 rows in steps of 5, 64, 110, 120 and 128, and
    a call writes a routing the caller can tell; ``asked`` are the rows its dispatcher was asked for."""

    def __init__(self):
        self.asked, self.calls = [], []

    def fallback_reason(self, **operands):
        rows = operands["x"].shape[0]
        self.asked.append(rows)
        return None if rows in (*range(15, 106, 5), 64, 110, 120, 128) else FallbackReason.NO_WORKLOAD

    def __call__(self, **call):
        self.calls.append(call)
        call["topk_ids"].copy_(torch.arange(16, dtype=torch.int32).expand_as(call["topk_ids"]))
        call["topk_weights"].fill_(1 / 16)


class UpProjection:
    """The routed experts' up projection: a linear that returns (its output, None)."""

    def __call__(self, latent):
        return "up", None


def k31_front_moe(experts_raise=False, **changed):
    """sglang's KimiK3MoE on its ROCm decode path as the route reads it, and what its own steps were handed:
    (the layer, the record); ``changed`` replace what the route reads of the layer or of its top-k's config."""
    seen = SimpleNamespace(routed=None, routing=None, presort=None)
    bias = torch.zeros(EXPERTS)
    config = SimpleNamespace(
        use_grouped_topk=True,
        num_expert_group=1,
        topk_group=1,
        custom_routing_function=None,
        scoring_func="sigmoid",
        correction_bias=bias,
        renormalize=True,
        num_fused_shared_experts=0,
        routed_scaling_factor=None,
        apply_routed_scaling_factor_on_output=False,
        top_k=16,
    )
    situ = type("SituAndMul", (), {"beta": 4.0, "linear_beta": 25.0})()

    def forward_routed(hidden_states, router_logits, routed_input, latent):
        """sglang's _forward_routed: its top-k asks route_radix4, or aiter's where the envs say so, for the routing
        of the logits, then the experts, whose aiter call takes off whatever sort was registered for it."""
        seen.routed = (hidden_states, router_logits, routed_input, latent)
        if sys.modules["sglang.srt.layers.moe.topk"].envs.SGLANG_K3_RADIX4_TOPK.get():
            seen.routing = ROUTE_RADIX4(router_logits, bias, 16, True, 1.0)
        else:
            seen.routing = BIASED_TOPK(hidden_states, router_logits, bias, 16, True)
        if experts_raise:
            raise RuntimeError("the experts failed")
        presorted = sys.modules.get("aiter.presorted_moe")
        if presorted is not None:
            seen.presort = presorted.pop_presorted_moe()

    # what the route reads of the layer through kimi_k3.moe_layer
    routes_read = {
        "a8w4_moe_min_tokens": None,
        "prefill_up_proj_cols": None,
        "row_sharded_tail_eligible": lambda rows, has_prefix: False,
        "defer_routed_cast_eligible": True,
        "route_quant_fuse_eligible": False,
        "front_weight": torch.empty(2 * SHARED + EXPERTS + FRONT_LATENT, FRONT_HIDDEN, dtype=BF16),
        "front_sizes": (2 * SHARED, EXPERTS, FRONT_LATENT),
        "forward_routed": forward_routed,
        "reduce_latent_and_shared": lambda buf: buf,
        "fused_latent_tail_eligible": False,
        "latent_norm": lambda latent: latent,
    }
    layer = {
        "moe_hidden_size": FRONT_LATENT,
        "next_attn_read": None,
        "experts": SimpleNamespace(num_experts=EXPERTS),
        "shared_experts": SimpleNamespace(
            act_fn=situ, down_proj=SimpleNamespace(weight=torch.empty(FRONT_HIDDEN, SHARED, dtype=BF16))
        ),
        "topk": SimpleNamespace(topk_config=config, waterfill_balancer=None, enable_waterfill=False),
        "routed_expert_up_proj": UpProjection(),
    }
    for name, value in changed.items():
        if name in vars(config):
            vars(config)[name] = value
        elif name in routes_read:
            routes_read[name] = value
        else:
            layer[name] = value
    return SimpleNamespace(**layer, routes_read=SimpleNamespace(**routes_read)), seen


@pytest.fixture
def k3_rocm(monkeypatch):
    """sglang 1.0.0's modules the route on Kimi-K3's fused forward reads, as stand-ins, and the front op's; and
    an aiter before its presort API, whatever aiter is installed, so that the routes' sort stays aiter's."""

    def module(name, **members):
        made = ModuleType(name)
        vars(made).update(members)
        monkeypatch.setitem(sys.modules, name, made)
        return made

    module(
        "sglang.srt.models.kimi_k3",
        use_symmetric_memory=lambda group, disabled: contextlib.nullcontext(),
        get_parallel=lambda: SimpleNamespace(tp_group=None),
        is_allocation_symmetric=lambda: False,
    )
    radix4 = module(
        "sglang.kernels.ops.moe.moe_route_radix4",
        available=lambda: True,
        covered=lambda scores, bias, topk, groups, topk_group: True,
    )
    radix4_on = SimpleNamespace(
        SGLANG_K3_RADIX4_TOPK=SimpleNamespace(get=lambda: True),
        SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK=SimpleNamespace(get=lambda: False),
    )
    module("sglang.srt.layers.moe.topk", envs=radix4_on)
    for package, member in (
        ("sglang.srt.models", "kimi_k3"),
        ("sglang.kernels.ops.moe", "moe_route_radix4"),
        ("sglang.srt.layers.moe", "topk"),
    ):
        module(package, **{member: sys.modules[f"{package}.{member}"]})
    sglang = SimpleNamespace(
        topk_uses_aiter=True,
        up_proj_column_split_min_tokens=4096,
        add3=lambda up, shared, prefix, prefetch_bc: (up, shared, prefix),
    )
    state = SimpleNamespace(op=FrontOp(), radix4=radix4, envs=radix4_on, sglang=sglang, runtime=False)
    monkeypatch.setattr(kimi_k3, "sglang_kimi_k3", lambda: sglang)
    monkeypatch.setattr(kimi_k3, "moe_layer", lambda moe: moe.routes_read)
    monkeypatch.setattr(kimi_k3.moe_blocks, "runtime_falls_back", lambda: state.runtime)
    monkeypatch.setattr(kimi_k3, "kimi_k3_moe_fused_front", state.op)
    monkeypatch.setitem(sys.modules, "aiter", ModuleType("aiter"))
    monkeypatch.delitem(sys.modules, "aiter.presorted_moe", raising=False)
    return state


def test_the_fused_front_takes_a_decode_batch_and_hands_sglangs_experts_its_rows_and_routing(
    k3_rocm, monkeypatch
):
    """One op for sglang's front GEMM and kimi_k3_moe_front_shared: the shared output into the buffer sglang
    all-reduces, the routed input and the routing to sglang's own _forward_routed, whose top-k gets the op's
    routing from route_radix4; then sglang's all-reduce and tail. kimi_k3_latent_moe, which does not take the
    fp32 front, is not asked."""
    monkeypatch.setattr(kimi_k3, "kimi_k3_latent_moe", lambda **_: pytest.fail("the latent MoE was asked"))
    rows = 40
    layer, seen = k31_front_moe()
    hidden = torch.zeros(rows, FRONT_HIDDEN, dtype=BF16)
    up, shared, prefix = K3_FUSED_FORWARD(layer, hidden, prefix_sum="prefix")
    (call,) = k3_rocm.op.calls
    assert call["x"] is hidden and call["front_weight"] is layer.routes_read.front_weight
    assert call["shared_w2"] is layer.shared_experts.down_proj.weight
    assert (call["renormalize"], call["beta"], call["linear_beta"], call["routed_scaling_factor"]) == (
        True,
        4.0,
        25.0,
        1.0,
    )
    hidden_states, logits, routed, latent = seen.routed
    assert hidden_states is hidden and routed is call["routed_input"]
    assert tuple(logits.shape) == (rows, EXPERTS) and logits.dtype == torch.float32
    assert tuple(routed.shape) == (rows, FRONT_LATENT) and routed.dtype == BF16
    # the experts' output rows and the op's shared rows are the two halves of the one buffer
    assert latent.data_ptr() + rows * FRONT_LATENT * 2 == call["shared_out"].data_ptr() == shared.data_ptr()
    assert seen.routing[0] is call["topk_weights"] and seen.routing[1] is call["topk_ids"]
    assert (up, prefix) == ("up", "prefix")


@pytest.mark.parametrize(
    "changed",
    [
        dict(a8w4_moe_min_tokens=20),
        dict(prefill_up_proj_cols=4, column_split_from=20),
        dict(row_sharded_tail_eligible=lambda rows, has_prefix: True),
        dict(runtime=True),
        dict(scoring_func="softmax"),
        dict(route_quant_fuse_eligible=True),
        dict(front_sizes=(2 * SHARED, EXPERTS, FRONT_LATENT // 2)),
        dict(radix4_off=True),
        dict(jit_grouped_topk=True),
    ],
    ids=lambda changed: next(iter(changed)),
)
def test_a_batch_that_is_not_the_fused_fronts_is_sglangs_with_no_op_asked(k3_rocm, changed):
    """A batch sglang's own forward takes another way (its A8W4 experts, its column-split or row-sharded tail,
    a graph mode or config that keeps MoE calls on sglang), a top-k that is not Kimi-K3's renormalized sigmoid
    ranking, a front other than [shared gate | up, router, latent], a top-k sglang would not send through
    route_radix4 (its JIT grouped router opted in among them): sglang's own forward, with no op asked and
    nothing allocated or staged."""
    k3_rocm.runtime = changed.pop("runtime", False)
    if changed.pop("radix4_off", False):
        k3_rocm.radix4.available = lambda: False
    if changed.pop("jit_grouped_topk", False):
        k3_rocm.envs.SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK = SimpleNamespace(get=lambda: True)
    if "column_split_from" in changed:
        k3_rocm.sglang.up_proj_column_split_min_tokens = changed.pop("column_split_from")
    layer, seen = k31_front_moe(**changed)
    assert K3_FUSED_FORWARD(layer, torch.zeros(25, FRONT_HIDDEN, dtype=BF16), prefix_sum=None) is (
        FallbackReason.OUT_OF_CONTRACT
    )
    assert seen.routed is None and (k3_rocm.op.asked, k3_rocm.op.calls) == ([], [])


@pytest.mark.parametrize("rows", [64, 128])
def test_the_fused_front_routes_for_aiters_top_k_at_kimi_k3_s_verify_rows(k3_rocm, rows):
    """With SGLANG_K3_RADIX4_TOPK off, Kimi-K3's recipe, the front at the rows of 8 and 16 requests is the one
    launch, and aiter's top-k of the experts' call returns the launch's routing."""
    aiter_router()
    layer, seen = k31_front_moe()
    out = K3_FUSED_FORWARD(layer, torch.zeros(rows, FRONT_HIDDEN, dtype=BF16), prefix_sum=None)
    assert out is not FallbackReason.OUT_OF_CONTRACT
    (call,) = k3_rocm.op.calls
    assert seen.routing[0] is call["topk_weights"] and seen.routing[1] is call["topk_ids"]


@pytest.mark.parametrize(("rows", "radix4"), [(64, True), (128, True), (80, False)])
def test_a_fused_front_with_no_kernel_for_its_router_at_its_rows_is_sglangs(k3_rocm, rows, radix4):
    """aiter's top-k is served at the verify rows alone, and those rows by route_radix4 not at all: no op is
    asked."""
    if not radix4:
        aiter_router()
    layer, seen = k31_front_moe()
    K3_FUSED_FORWARD(layer, torch.zeros(rows, FRONT_HIDDEN, dtype=BF16), prefix_sum=None)
    assert k3_rocm.op.asked == [] and seen.routed is None


@pytest.mark.parametrize(
    "asked_otherwise",
    [
        dict(topk=8),
        dict(num_expert_group=2),
        dict(topk_group=2),
        dict(num_fused_shared_experts=1),
        dict(apply_routed_scaling_factor_on_output=True),
    ],
    ids=lambda asked: next(iter(asked)),
)
def test_aiters_top_k_asked_another_way_than_the_front_routed_is_sglangs(asked_otherwise):
    scores, bias = torch.zeros(64, EXPERTS), torch.zeros(EXPERTS)
    routing = torch.zeros(64, 16), torch.zeros(64, 16, dtype=torch.int32)
    hidden = torch.zeros(64, 4)

    moe_topk.stage_kimi_k3_aiter_routing(scores, bias, *routing, True, 1.0)
    assert BIASED_TOPK(hidden, scores, bias, 16, True)[1] is routing[1] and moe_topk.staged_routing_taken()

    moe_topk.stage_kimi_k3_aiter_routing(scores, bias, *routing, True, 1.0)
    asked = {"topk": 16, **asked_otherwise}
    out = BIASED_TOPK(hidden, scores, bias, asked.pop("topk"), True, **asked)
    assert out is FallbackReason.OUT_OF_CONTRACT and not moe_topk.staged_routing_taken()


@pytest.mark.parametrize(
    "changed",
    [
        dict(route_quant_fuse_eligible=True),
        dict(scoring_func="softmax"),
        dict(jit_grouped_topk=True),
        dict(topk_not_aiters=True),
    ],
    ids=lambda changed: next(iter(changed)),
)
def test_a_batch_the_fused_front_refuses_is_sglangs_under_aiters_top_k_too(k3_rocm, changed):
    aiter_router()
    if changed.pop("jit_grouped_topk", False):
        k3_rocm.envs.SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK = SimpleNamespace(get=lambda: True)
    if changed.pop("topk_not_aiters", False):
        k3_rocm.sglang.topk_uses_aiter = False
    layer, seen = k31_front_moe(**changed)
    out = K3_FUSED_FORWARD(layer, torch.zeros(64, FRONT_HIDDEN, dtype=BF16), prefix_sum=None)
    assert out is FallbackReason.OUT_OF_CONTRACT
    assert seen.routed is None and (k3_rocm.op.asked, k3_rocm.op.calls) == ([], [])


def test_the_fused_front_does_not_ask_route_radix4_what_aiters_top_k_takes(k3_rocm):
    aiter_router()
    k3_rocm.radix4.covered = lambda *_: False
    layer, seen = k31_front_moe()
    K3_FUSED_FORWARD(layer, torch.zeros(64, FRONT_HIDDEN, dtype=BF16), prefix_sum=None)
    assert len(k3_rocm.op.calls) == 1 and seen.routed is not None


def test_the_sorted_front_is_not_asked_at_the_rows_that_route_for_aiters_top_k(k3_presort):
    """The sorted op routes as route_radix4 does: a workload of it at these rows must not bring it in."""
    aiter_router()
    k3_presort.op.fallback_reason = lambda **_: None
    layer, _ = k31_front_moe()
    K3_FUSED_FORWARD(layer, torch.zeros(64, FRONT_HIDDEN, dtype=BF16), prefix_sum=None)
    assert k3_presort.op.calls == [] and len(k3_presort.plain.calls) == 1


def test_the_fused_front_leaves_the_sort_to_aiter_at_kimi_k3_s_verify_rows(k3_presort):
    aiter_router()
    layer, seen = k31_front_moe()
    K3_FUSED_FORWARD(layer, torch.zeros(64, FRONT_HIDDEN, dtype=BF16), prefix_sum=None)
    assert k3_presort.op.calls == [] and len(k3_presort.plain.calls) == 1 and seen.presort is None


def test_rows_the_fused_front_has_no_workload_for_are_sglangs_before_anything_runs(k3_rocm):
    """The op is asked before anything is allocated, staged or run: rows it declines are sglang's own forward,
    with the op's reason."""
    layer, seen = k31_front_moe()
    out = K3_FUSED_FORWARD(layer, torch.zeros(10, FRONT_HIDDEN, dtype=BF16), prefix_sum=None)
    assert out is FallbackReason.NO_WORKLOAD
    assert seen.routed is None and (k3_rocm.op.asked, k3_rocm.op.calls) == ([10], [])
    # nothing was staged: the next route_radix4 call is sglang's
    assert not moe_topk.staged_routing_taken()


class SortedFrontOp(FrontOp):
    """kimi_k3_moe_fused_front_sorted's stand-in: its dispatcher takes a call of the op's contract (the
    contract's own key of it: dtypes, shapes, the sort's sizes, no two written tensors sharing a byte) at the
    rows at which aiter's BM = 16 kernels run the experts, 15 and 70 to 120 in steps of 10."""

    contract_key = staticmethod(
        FastKeyFnGenerator(
            FastKeyCodec.from_contract(KIMI_K3_MOE_FUSED_FRONT_SORTED), torch.device("cpu")
        ).generate()
    )

    def fallback_reason(self, **operands):
        call = {param.name: param.default for param in KIMI_K3_MOE_FUSED_FRONT_SORTED.api_params} | operands
        if self.contract_key(call) is None:
            return FallbackReason.OUT_OF_CONTRACT
        return None if operands["x"].shape[0] in (15, *range(70, 121, 10)) else FallbackReason.NO_WORKLOAD

    def __call__(self, **call):
        assert self.fallback_reason(**call) is None
        super().__call__(**call)


@pytest.fixture
def k3_presort(monkeypatch, k3_rocm):
    """aiter's presort module as a stand-in (one registration, taken off by whoever pops it; a check of it against
    a routing's pointers and sizes) and the sorted front op's, beside ``k3_rocm``'s."""
    held = []

    def match(aux, topk_ids, topk_weight, *, block_m, num_experts, topk):
        keys = (topk_ids.data_ptr(), topk_weight.data_ptr(), topk_ids.shape[0], block_m, num_experts, topk)
        names = ("topk_ids_ptr", "topk_weights_ptr", "M", "block_m", "num_experts", "topk")
        return aux if tuple(aux[name] for name in names) == keys else None

    presorted = ModuleType("aiter.presorted_moe")
    vars(presorted).update(
        PRESORTED_MOE_BLOCK_M=16,
        aux_sort_capacity=lambda rows, topk, experts, block: (
            (rows * topk + min(experts, rows * topk) * (block - 1) + block - 1) // block * block
        ),
        match_presorted_moe=match,
        register_presorted_moe=lambda aux: held.__setitem__(slice(None), [] if aux is None else [aux]),
        pop_presorted_moe=lambda: held.pop() if held else None,
    )
    aiter = ModuleType("aiter")
    aiter.presorted_moe = presorted
    monkeypatch.setitem(sys.modules, "aiter", aiter)
    monkeypatch.setitem(sys.modules, "aiter.presorted_moe", presorted)
    op = SortedFrontOp()
    monkeypatch.setattr(kimi_k3, "kimi_k3_moe_fused_front_sorted", op)
    return SimpleNamespace(op=op, plain=k3_rocm.op, registered=presorted.pop_presorted_moe)


def test_the_fused_front_sorts_the_routes_for_aiters_experts_and_registers_the_sort_for_their_call(
    k3_presort,
):
    """Where the sorted front op takes the rows, its launch also writes aiter's BM = 16 sort of the routes and
    zeroes the experts' output rows: the experts' call finds the six arrays registered with the routing they
    are of and the zeroed output, and nothing is registered once it returned."""
    rows = 80
    layer, seen = k31_front_moe()
    K3_FUSED_FORWARD(layer, torch.zeros(rows, FRONT_HIDDEN, dtype=BF16), prefix_sum="prefix")
    (call,) = k3_presort.op.calls
    assert k3_presort.plain.calls == []
    latent = seen.routed[3]
    assert call["moe_out"] is latent and call["routed_input"] is seen.routed[2]
    sort_rows = (rows * 16 + min(EXPERTS, rows * 16) * 15 + 15) // 16 * 16
    sizes = {
        "sorted_token_ids": sort_rows,
        "sorted_weights": sort_rows,
        "sorted_expert_ids": sort_rows // 16,
        "num_valid_ids": 2,
        "m_indices": sort_rows,
        "reverse_sorted": rows * 16,
    }
    for name, size in sizes.items():
        assert seen.presort[name] is call[name] and tuple(call[name].shape) == (size,)
        assert call[name].dtype == (torch.float32 if name == "sorted_weights" else torch.int32)
    assert seen.routing[0] is call["topk_weights"] and seen.routing[1] is call["topk_ids"]
    assert (seen.presort["topk_ids_ptr"], seen.presort["topk_weights_ptr"]) == (
        call["topk_ids"].data_ptr(),
        call["topk_weights"].data_ptr(),
    )
    assert [seen.presort[name] for name in ("M", "block_m", "num_experts", "topk")] == [rows, 16, EXPERTS, 16]
    assert seen.presort["moe_buf_zeroed"] is True and seen.presort["moe_buf_ptr"] == latent.data_ptr()
    assert k3_presort.registered() is None


def test_rows_the_sorted_front_does_not_take_get_the_front_alone_and_no_sort_is_registered(k3_presort):
    """At rows where aiter's experts sort inside their own first stage the sorted op has no workload: the front
    is kimi_k3_moe_fused_front's launch, and the experts' call finds nothing registered."""
    layer, seen = k31_front_moe()
    K3_FUSED_FORWARD(layer, torch.zeros(40, FRONT_HIDDEN, dtype=BF16), prefix_sum=None)
    assert k3_presort.op.calls == [] and len(k3_presort.plain.calls) == 1
    assert seen.routed is not None and seen.presort is None and k3_presort.registered() is None


def test_no_sort_stays_registered_when_the_experts_raise(k3_presort):
    """A registration is for the experts' call it was made before: when that call raises before aiter took it
    off, it is taken off on the way out, so that no later call finds a sort of other routes."""
    layer, seen = k31_front_moe(experts_raise=True)
    with pytest.raises(RuntimeError, match="the experts failed"):
        K3_FUSED_FORWARD(layer, torch.zeros(80, FRONT_HIDDEN, dtype=BF16), prefix_sum=None)
    assert len(k3_presort.op.calls) == 1 and seen.presort is None
    assert k3_presort.registered() is None
    # the experts' top-k got the routing before they raised
    assert moe_topk.staged_routing_taken()


@pytest.mark.parametrize(
    "other",
    [
        {"verdict": ("kimi_k3_reduce_scatter: disabled", ())},
        {"verdict": ("", ("rs_pkg", "other_ag_pkg"))},
        {"set_up": False},
    ],
    ids=["a rank declines", "the ranks' kernels differ", "a rank's group is not set up"],
)
def test_kimi_k3_s_moe_tail_where_the_ranks_do_not_all_serve_the_collectives_is_sglang_s(
    k3_tail, k3_moe_route, other
):
    """Every rank alike takes sglang's single all-reduce, on the block unpadded, and keeps it from then on."""
    for name, value in other.items():
        setattr(k3_tail.others, name, value)
    moe = k3_moe(k3_tail)
    for _ in range(2):
        out = k3_moe_route(moe, torch.zeros(13, HIDDEN, dtype=torch.bfloat16), prefix_sum=None)
        assert out.shape == (13, HIDDEN)
    assert k3_tail.all_reduced == [13 * (LATENT + HIDDEN)] * 2
    assert k3_tail.rs.calls == [] and k3_tail.ag.calls == [] and k3_tail.rs.asked == 1


def test_kimi_k3_s_moe_tail_where_this_rank_declines_is_sglang_s(k3_tail, k3_moe_route):
    k3_tail.rs.package = FallbackReason.DISABLED
    k3_moe_route(k3_moe(k3_tail), torch.zeros(16, HIDDEN, dtype=torch.bfloat16), prefix_sum=None)
    assert k3_tail.all_reduced == [16 * (LATENT + HIDDEN)] and k3_tail.set_up == []


@pytest.mark.parametrize(
    ("row_stream", "residual_rows"),
    [(False, 2), (True, 13)],
    ids=["the residual on this rank's rows", "the stream left on a rank's rows"],
)
def test_kimi_k3_s_moe_tail_on_gfx950_whose_rows_the_next_layers_hold_is_sglang_s(
    k3_tail, row_stream, residual_rows
):
    """sglang 1.0.0's row-sharded tail on gfx950 runs on the op's partial sums, padded to 16 rows, where the decoder
    layer hands the residual on this rank's padded rows or the next layers read the stream on them."""
    moe, residual = k3_moe(k3_tail, row_stream=row_stream), torch.zeros(residual_rows, HIDDEN)
    route = KIMI_K3_MOES["_forward_fused_hip"]
    out = route(moe, torch.zeros(13, HIDDEN, dtype=torch.bfloat16), prefix_sum=residual)
    ((latent, shared, rows, prefix),) = k3_tail.row_tails
    assert out == "sglang's row tail" and rows == 13 and prefix is residual
    assert latent.shape == (16, LATENT) and latent[:13].eq(1).all() and shared[:13].eq(2).all()
    assert k3_tail.rs.asked == 0 and k3_tail.all_reduced == []


@pytest.mark.parametrize(
    ("verify", "prefill", "served"),
    [
        ("out", None, "verify"),
        (FallbackReason.NO_WORKLOAD, "out", "prefill"),
        (FallbackReason.NO_WORKLOAD, FallbackReason.OUT_OF_CONTRACT, FallbackReason.NO_WORKLOAD),
    ],
    ids=["verify_serves", "prefill_serves", "neither"],
)
def test_mxfp4_router_experts_take_a_prefill_chunk_the_verify_op_does_not(
    monkeypatch, verify, prefill, served
):
    """A token count no verify schema lists (a prefill chunk) goes to the prefill op with the same arguments; when
    neither op serves, the route returns the verify op's reason and sglang runs the block."""
    block = mxfp4_block(monkeypatch, intermediate_pad=128)
    calls = []

    def op(name, result):
        def call(**kwargs):
            calls.append((name, kwargs))
            return result

        return call

    monkeypatch.setattr(qwen2_moe, "qwen2_moe_mxfp4_router_experts", op("verify", verify))
    monkeypatch.setattr(qwen2_moe, "qwen2_moe_mxfp4_router_experts_prefill", op("prefill", prefill))
    out = QWEN2_ROUTER_EXPERTS(block, torch.zeros(4, 8))
    assert out == (
        served if isinstance(served, FallbackReason) else {"verify": verify, "prefill": prefill}[served]
    )
    assert [name for name, _ in calls] == (["verify"] if served == "verify" else ["verify", "prefill"])
    assert all(kwargs == calls[0][1] for _, kwargs in calls)


@pytest.mark.parametrize(
    ("context", "masked"),
    [
        (padding_bound(None), False),
        (padding_bound(torch.tensor([3])), True),
        # 0.5.22's ForwardContext holds only the attention backend, and its top-k masks no rows
        (SimpleNamespace(attn_backend=None), False),
    ],
    ids=["no_padding", "padded_rows", "sglang_0_5_22"],
)
def test_a_qwen2_moe_chunk_whose_padded_rows_sglang_masks_stays_on_sglang(monkeypatch, context, masked):
    """Where sglang 0.5.23's forward context gives the top-k a bound, it masks the chunk's rows past it, and the
    ops route every row: neither the verify op nor the prefill op is asked for such a chunk."""
    block = mxfp4_block(monkeypatch, intermediate_pad=128)
    forward_context(monkeypatch, context)
    asked = []
    monkeypatch.setattr(
        qwen2_moe,
        "qwen2_moe_mxfp4_router_experts",
        lambda **_: asked.append("verify") or FallbackReason.NO_WORKLOAD,
    )
    monkeypatch.setattr(
        qwen2_moe, "qwen2_moe_mxfp4_router_experts_prefill", lambda **_: asked.append("prefill") or "out"
    )
    out = QWEN2_ROUTER_EXPERTS(block, torch.zeros(4, 8))
    assert (out, asked) == (
        (FallbackReason.OUT_OF_CONTRACT, []) if masked else ("out", ["verify", "prefill"])
    )


@pytest.mark.parametrize(
    "gates",
    [
        # sglang's LoRA layer wraps the base layer in another class and keeps its weight attribute
        {"gate": plain_linear("ReplicatedLinearWithLoRA")},
        {"gate": plain_linear("ReplicatedLinear", bias=torch.zeros(1))},
        {"gate": plain_linear("ReplicatedLinear", quant_method=SimpleNamespace())},
        # the shared gate sglang builds on a CPU with AMX, which its forward runs through the layer
        {"shared_expert_gate": plain_linear("ReplicatedLinear")},
        {"shared_expert_gate": torch.nn.Linear(8, 1, bias=True)},
    ],
    ids=["router_lora", "router_bias", "router_quantized", "shared_gate_other_class", "shared_gate_bias"],
)
def test_a_qwen2_moe_block_whose_gates_are_not_plain_linears_stays_on_sglang(monkeypatch, gates):
    """The ops multiply by the router's and the shared gate's weights as stored. A LoRA layer around the router
    adds its adapter, a bias adds its term and another class may do more in sglang's own path, so such a block
    is sglang's: no op is asked."""
    block = mxfp4_block(monkeypatch, intermediate_pad=128)
    vars(block).update(gates)
    for op in ("qwen2_moe_mxfp4_router_experts", "qwen2_moe_mxfp4_router_experts_prefill"):
        monkeypatch.setattr(qwen2_moe, op, lambda **_: pytest.fail("an op was asked"))
    assert QWEN2_ROUTER_EXPERTS(block, torch.zeros(4, 8)) is FallbackReason.OUT_OF_CONTRACT


@pytest.mark.parametrize(
    "prefill", ["out", FallbackReason.OUT_OF_CONTRACT], ids=["served", "below_its_range"]
)
def test_a_breakable_prefill_graph_records_the_mxfp4_prefill_op_alone(monkeypatch, prefill):
    """sglang's breakable prefill CUDA graph records prefill chunks, one graph per padded bucket: an MXFP4 block
    there asks the prefill op only (the verify op lists decode batch sizes), and where the prefill op does not
    serve the bucket, sglang's own path is recorded."""
    block = mxfp4_block(monkeypatch, intermediate_pad=128)
    falls_back = []
    monkeypatch.setattr(
        qwen2_moe.moe_blocks, "runtime_falls_back", lambda **kwargs: falls_back.append(kwargs) or False
    )
    monkeypatch.setattr(qwen2_moe.moe_blocks, "in_breakable_cuda_graph", lambda: True)
    monkeypatch.setattr(
        qwen2_moe, "qwen2_moe_mxfp4_router_experts", lambda **_: pytest.fail("verify op asked")
    )
    asked = []
    monkeypatch.setattr(
        qwen2_moe, "qwen2_moe_mxfp4_router_experts_prefill", lambda **call: asked.append(call) or prefill
    )
    assert QWEN2_ROUTER_EXPERTS(block, torch.zeros(4, 8)) == prefill
    assert len(asked) == 1 and falls_back == [{"allow_breakable": True}]


def test_a_breakable_prefill_graph_keeps_fp8_qwen2_moe_blocks_on_sglang(monkeypatch):
    """The FP8 ops are not meant for a breakable prefill graph: such a block stays on sglang there."""
    block = mxfp4_block(monkeypatch)
    block.experts.scheme = type("Fp8MoEMethod", (), {})()
    monkeypatch.setattr(qwen2_moe.moe_blocks, "in_breakable_cuda_graph", lambda: True)
    for op in ("qwen2_moe_fp8_router_experts", "qwen2_moe_router", "qwen2_moe_fp8_experts"):
        monkeypatch.setattr(qwen2_moe, op, lambda **_: pytest.fail("an op was asked"))
    assert QWEN2_ROUTER_EXPERTS(block, torch.zeros(4, 8)) is FallbackReason.OUT_OF_CONTRACT


def test_a_deepseek_v2_moe_on_an_expert_parallel_rank_checks_its_experts_as_aiter_runs_them(monkeypatch):
    """On an expert-parallel rank the front op takes the steps up to aiter's expert GEMMs and aiter runs the
    experts, clamping their SwiGLU (GLM-5.3-Flash's limit 10): the experts are checked once, as aiter's."""
    moe_ep_size(monkeypatch, 4)
    topk = ModuleType("sglang.srt.layers.moe.topk")
    topk.TopK, topk.StandardTopKOutput = type("TopK", (), {}), tuple
    monkeypatch.setitem(sys.modules, topk.__name__, topk)
    monkeypatch.setitem(
        sys.modules, "sglang.srt.models.deepseek_v2", ModuleType("sglang.srt.models.deepseek_v2")
    )
    monkeypatch.setattr(deepseek_v2.moe_blocks, "runtime_falls_back", lambda: False)
    monkeypatch.setattr(deepseek_v2.moe_blocks, "masks_padded_rows", lambda: True)
    checked = []
    monkeypatch.setattr(
        deepseek_v2.moe_blocks,
        "experts_fall_back",
        lambda experts, formats, **kwargs: checked.append((formats, kwargs)) or True,
    )
    layer = SimpleNamespace(
        _fuse_shared_experts_inside_sbo=False,
        is_hash=False,
        gate=SimpleNamespace(e_score_correction_bias_vl=None),
        experts=None,
        topk=SimpleNamespace(topk_config=SimpleNamespace(correction_bias=None)),
    )
    assert DEEPSEEK_V2_MOE(layer, torch.zeros(4, 8)) is FallbackReason.OUT_OF_CONTRACT
    assert checked == [(("Fp8MoEMethod",), {"clamped_by_aiter": True})]


@pytest.mark.parametrize(("rows", "block_m"), [(1, 16), (32, 16), (33, 32), (128, 32)])
def test_a_deepseek_v2_front_first_sorts_at_aiters_untuned_tile(rows, block_m):
    """With no tuned config aiter's fused_moe takes per-1x128 fp8 experts two-stage at 16 rows a tile up to 32
    tokens and on its one-stage asm kernels, 32 rows a tile, above: the front sorts at that tile until aiter's
    sort says otherwise."""
    assert deepseek_v2.aiter_sort_block_m(rows) == block_m
