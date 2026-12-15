# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the model routes leave to sglang before asking an op, on stand-ins of sglang 0.5.23 (and
of 0.5.22's forward context, for a route that declares both)."""

import contextlib
import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from aklr.core.runtime.dispatch import FallbackReason
from aklr.plugins.sglang import hook
from aklr.plugins.sglang.models.deepseek_v2 import api as deepseek_v2
from aklr.plugins.sglang.models.deepseek_v4_moe import api as deepseek_v4_moe
from aklr.plugins.sglang.models.kimi_k3 import api as kimi_k3
from aklr.plugins.sglang.models.kimi_k3 import failstop
from aklr.plugins.sglang.models.qwen2_moe import api as qwen2_moe
from aklr.plugins.sglang.models.qwen3_5 import api as qwen3_5
from aklr.plugins.sglang.models.qwen3_moe import api as qwen3_moe
from aklr.plugins.sglang.models.qwen3_next import api as qwen3_next

ROUTES = {declared.target: declared.route for declared in hook.routes()}
DEEPSEEK_V2_MOE = ROUTES["sglang.srt.models.deepseek_v2.DeepseekV2MoE.forward_normal"]
QWEN2_ROUTER_EXPERTS = ROUTES["sglang.srt.models.qwen2_moe.Qwen2MoeSparseMoeBlock._forward_router_experts"]
QWEN3_MOE = ROUTES["sglang.srt.models.qwen3_moe.Qwen3MoeSparseMoeBlock.forward_normal"]
MLA_OUTPUT_GATE = ROUTES["sglang.srt.models.kimi_k3.KimiK3MLAAttention._compute_output_gate"]
DCP_VERIFY = ROUTES["sglang.srt.layers.attention.aiter_backend.AiterAttnBackend._forward_verify_dcp"]
GDN = {
    qwen3_5: ROUTES["sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet.forward"],
    qwen3_next: ROUTES["sglang.srt.models.qwen3_next.Qwen3GatedDeltaNet.forward"],
}


@pytest.fixture
def moe_checks(monkeypatch):
    """The checks after DeepSeek-V2's own, recorded when reached, which send the call back to sglang."""
    reached = []
    monkeypatch.setattr(deepseek_v2.moe_blocks, "runtime_falls_back", lambda: reached.append(True) or True)
    for op in ("deepseek_v2_mxfp4_moe", "deepseek_v2_fp8_moe"):
        monkeypatch.setattr(deepseek_v2, op, lambda **_: pytest.fail("an op was asked"))
    return reached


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


def test_a_deepseek_v4_moe_whose_top_k_hashes_token_ids_stays_on_sglang(monkeypatch, moe_checks):
    """DeepSeek-V4's first layers pick experts by token id, not by router score: neither
    DeepSeek-V2's ops nor deepseek_v4_moe take them."""
    monkeypatch.setattr(deepseek_v4_moe, "deepseek_v4_moe", lambda **_: pytest.fail("an op was asked"))
    # sglang's HashTopK has no topk_config
    block = SimpleNamespace(is_hash=True, gate=SimpleNamespace(), topk=SimpleNamespace())
    hidden_states = torch.zeros(4, 8, dtype=torch.bfloat16)
    assert DEEPSEEK_V2_MOE(block, hidden_states) is FallbackReason.OUT_OF_CONTRACT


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


def k3_moe(ops, row_stream=False):
    """Kimi-K3's MoE block as the route reads it: the latent norm the identity, the up projection a sum over the
    latent width into every hidden column; sglang's all-reduce recorded. On gfx950, sglang's row-sharded tail (from
    blocks of ROWS_MIN rows that hold a residual) records its calls, ``row_stream`` whether it leaves the stream on a
    rank's rows; no column-split tail, no next attention's read, no fused latent tail."""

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


class FusedMoE(SimpleNamespace):
    """sglang's FusedMoE, by class name."""


class StandardDispatcher(SimpleNamespace):
    """sglang's StandardDispatcher, by class name."""


class Fp8MoEMethod(SimpleNamespace):
    """sglang's Fp8MoEMethod, by class name."""


def deepseek_v4_block(fused_moe_kwargs):
    """A DeepSeek-V4 MoE block on ROCm as sglang 0.5.23 builds it: MoEGate's bf16 router, the
    sqrtsoftplus top-k with the shared expert fused into the last slot, the MXFP4 experts on
    AiterRunnerCore with the quant info naming ``fused_moe_kwargs``."""
    info = SimpleNamespace(
        quant_type=SimpleNamespace(value="per_1x32"),
        swiglu_limit=10.0,
        a13_scale=None,
        a2_scale=None,
        b13=None,
        b2=None,
        expert_mask=None,
        doweight_stage1=False,
        hidden_pad=0,
        intermediate_pad=0,
        fused_moe_kwargs=fused_moe_kwargs,
        fp8_activations=True,
        w13_weight=SimpleNamespace(is_shuffled=True),
        w13_scale="w13_scale",
        w2_weight="w2",
        w2_scale="w2_scale",
    )
    runner = SimpleNamespace(
        runner_backend=SimpleNamespace(is_aiter=lambda: True),
        config=SimpleNamespace(
            activation="silu",
            is_gated=True,
            apply_router_weight_on_input=False,
            no_combine=False,
            gemm1_alpha=None,
            gemm1_clamp_limit=None,
            gate_up_interleaved=True,
        ),
    )
    quant_method = Fp8MoEMethod(
        is_fp4_expert=True, runner=runner, maybe_get_hip_aiter_quant_info=lambda _: info
    )
    experts = FusedMoE(dispatcher=StandardDispatcher(), reduce_results=False, quant_method=quant_method)
    routing = SimpleNamespace(
        scoring_func="sqrtsoftplus",
        use_grouped_topk=False,
        torch_native=False,
        custom_routing_function=None,
        correction_bias="bias",
        routed_scaling_factor=2.5,
        num_shared_topk_slots=1,
        top_k=7,
        renormalize=True,
        fused_shared_experts_scaling_factor=None,
    )
    gate = SimpleNamespace(
        weight=torch.zeros(8, 8, dtype=torch.bfloat16),
        e_score_correction_bias_vl=None,
        tiny_router_gemm_max_tokens=-1,
        rocm_router_max_tokens=-1,
    )
    return SimpleNamespace(
        is_hash=False,
        _fuse_shared_experts_inside_sbo=False,
        shared_experts=None,
        num_fused_shared_experts=1,
        routed_scaling_factor_fused_in_topk=True,
        reduce_results=False,
        gate=gate,
        topk=SimpleNamespace(topk_config=routing),
        experts=experts,
    )


@pytest.fixture
def deepseek_v4_runtime(monkeypatch):
    """sglang 0.5.23 and aiter on a gfx95 server serving gate and up interleaved, no runtime mode
    that sends a MoE block back; deepseek_v4_moe's op replaced by a recorder."""
    gate_mode = SimpleNamespace(INTERLEAVE=SimpleNamespace(value="interleave"))
    modules = {
        "aiter": {
            "ActivationType": SimpleNamespace(Silu="silu"),
            "QuantType": SimpleNamespace(),
            "dtypes": None,
        },
        "aiter.fused_moe": {
            "resolve_activation_dtype": lambda *_, **__: pytest.fail("fp8 activations are set")
        },
        "aiter.ops": {},
        "aiter.ops.flydsl": {},
        "aiter.ops.flydsl.moe_common": {"GateMode": gate_mode},
        "sglang.srt.environ": {
            "envs": SimpleNamespace(SGLANG_USE_AITER_MOE_GU_ITLV=SimpleNamespace(get=lambda: True))
        },
        "sglang.srt.utils": {"is_gfx95_supported": lambda: True},
        "sglang.srt.layers.moe": {
            "topk": SimpleNamespace(
                _use_aiter=True,
                _is_hip=True,
                _skip_hip_pad_mask=False,
                has_per_rank_fused_shared_slots=lambda _: False,
                is_expert_remapping_enabled=lambda: False,
            )
        },
        "sglang.srt.layers.zero_copy_context": {"ctx": SimpleNamespace(moe_output=None)},
        "sglang.kernels.ops.moe": {
            "smallm_moe_gfx950": SimpleNamespace(DIM=4096, smallm_moe_enabled=lambda: True)
        },
    }
    for name, attributes in modules.items():
        module = ModuleType(name)
        module.__dict__.update(attributes)
        monkeypatch.setitem(sys.modules, name, module)
    sglang_layers = ModuleType("sglang.srt.layers")
    sglang_layers.zero_copy_context = sys.modules["sglang.srt.layers.zero_copy_context"]
    monkeypatch.setitem(sys.modules, "sglang.srt.layers", sglang_layers)
    monkeypatch.setattr(deepseek_v4_moe.moe_blocks, "runtime_falls_back", lambda **_: False)
    monkeypatch.setattr(deepseek_v4_moe.moe_blocks, "masks_padded_rows", lambda: False)
    calls = []
    monkeypatch.setattr(deepseek_v4_moe, "deepseek_v4_moe", lambda **kwargs: calls.append(kwargs) or "out")
    return calls


@pytest.mark.parametrize(
    "fused_moe_kwargs",
    [None, {"gate_mode": "interleave"}],
    ids=["gate_mode_left_to_the_runner", "gate_mode_named_interleave"],
)
def test_a_deepseek_v4_moe_block_with_gate_and_up_interleaved_runs_as_the_op(
    deepseek_v4_runtime, fused_moe_kwargs
):
    """sglang 0.5.23's MXFP4 experts name no gate_mode and leave it to AiterRunnerCore, which on gfx95
    picks interleave: the block runs as the op, as when the quant info names interleave itself."""
    hidden_states = torch.zeros(4, 8, dtype=torch.bfloat16)
    out = deepseek_v4_moe.forward_normal(deepseek_v4_block(fused_moe_kwargs), hidden_states)
    assert out == "out"
    assert len(deepseek_v4_runtime) == 1


def test_a_deepseek_v4_moe_block_with_gate_and_up_separated_stays_on_sglang(deepseek_v4_runtime):
    hidden_states = torch.zeros(4, 8, dtype=torch.bfloat16)
    out = deepseek_v4_moe.forward_normal(deepseek_v4_block({"gate_mode": "separated"}), hidden_states)
    assert out is FallbackReason.OUT_OF_CONTRACT
    assert deepseek_v4_runtime == []
