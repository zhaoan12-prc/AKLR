# SPDX-License-Identifier: MIT
# Copyright (C) 2025-2026, Advanced Micro Devices, Inc. All rights reserved.

"""What the contracts say, in torch, in fp32: every input decoded to fp32 and nothing rounded or
quantized in between but what a contract rounds: the router's logits, in the dtype sglang's
MoEGate returns them in, and in deepseek_v2_fp8_moe each fp8 linear's input, as the checkpoint's
FP8 scheme quantizes it (fp8_linear)."""

import torch

from aklr.core.contract.reference import OpReference
from aklr.core.contract.semantics import rounded_to_bfloat16
from aklr.plugins.aiter.provider.fused_moe.reference import mxfp4_weight

__all__ = [
    "DeepseekV2Fp8MoeFrontReference",
    "DeepseekV2Fp8MoeReference",
    "DeepseekV2Mxfp4MoeReference",
    "fp8_linear",
]

_FP8_BLOCK = 128


def _mlp(x, gate_up, down):
    """down(silu(gate) * up), gate and up the halves of x gate_up^T."""
    gate, up = (x @ gate_up.T).chunk(2, dim=-1)
    return (torch.nn.functional.silu(gate) * up) @ down.T


def _routed(logits, bias, topk, renormalize, routed_scaling_factor):
    """Each token's topk experts by sigmoid score plus ``bias``, and their weights."""
    scores = logits.sigmoid()
    ids = (scores + bias).topk(topk, dim=-1).indices
    weights = scores.gather(-1, ids)
    if renormalize:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    return ids, weights * routed_scaling_factor


def _experts(x, ids, weights, mlp):
    """Each token's experts, ``mlp(rows, e)`` expert e on its rows, weighed and summed."""
    out = torch.zeros_like(x)
    for e in ids.unique().tolist():
        tokens, slots = (ids == e).nonzero(as_tuple=True)
        out.index_add_(0, tokens, weights[tokens, slots, None] * mlp(x[tokens], e))
    return out


def _with_shared_slot(ids, weights, n_routed):
    """The routing with the shared expert appended: the last slot, at weight 1."""
    shared = torch.full_like(ids[:, :1], n_routed)
    return (
        torch.cat([ids, shared], dim=-1),
        torch.cat([weights, torch.ones_like(weights[:, :1])], dim=-1),
    )


class DeepseekV2Mxfp4MoeReference(OpReference):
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
        routed_scaling_factor,
        **_,
    ):
        """On hidden_states, each token's routed experts and the shared one (the last slot) at
        weight 1, the MXFP4 weights dequantized per 32 values. Rounding point: the router's
        logits round to hidden_states' dtype, bf16."""
        x = hidden_states.float()
        logits = rounded_to_bfloat16(x @ router_weight.float().T)
        ids, weights = _routed(logits, correction_bias.float(), topk, renormalize, routed_scaling_factor)
        ids, weights = _with_shared_slot(ids, weights, router_weight.shape[0])

        def mlp(rows, e):
            return _mlp(rows, mxfp4_weight(w1[e], w1_scale[e]), mxfp4_weight(w2[e], w2_scale[e]))

        return {"out": _experts(x, ids, weights, mlp).to(hidden_states.dtype)}


def _first_largest(values, k):
    """The indices of each row's k largest values, the lower index first among equals."""
    return torch.sort(values, dim=-1, descending=True, stable=True).indices[..., :k]


def _grouped_routed(logits, bias, topk, num_expert_group, topk_group, renormalize, routed_scaling_factor):
    """Each token's topk experts by sigmoid score plus ``bias`` within its topk_group best
    groups, a group scored by its two best biased scores summed, and their weights."""
    scores = logits.sigmoid()
    biased = scores + bias
    groups = biased.unflatten(-1, (num_expert_group, -1))
    group_scores = groups.topk(2, dim=-1).values.sum(dim=-1)
    kept = torch.zeros_like(group_scores, dtype=torch.bool)
    kept.scatter_(-1, _first_largest(group_scores, topk_group), True)
    allowed = kept.repeat_interleave(groups.shape[-1], dim=-1)
    ids = _first_largest(biased.masked_fill(~allowed, float("-inf")), topk)
    weights = scores.gather(-1, ids)
    if renormalize:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    return ids, weights * routed_scaling_factor


def fp8_linear(x, weight, scale):
    """x weight^T of an fp8 weight [n, k] with its scale per 128 x 128 block, x taken as the
    checkpoint's FP8 scheme quantizes it (sglang's fp8 MoE on aiter, per_128x128): in bf16,
    then each 1 x 128 group in fp8 at a scale of its amax / 448."""
    n, k = weight.shape
    block_scale = scale.repeat_interleave(_FP8_BLOCK, 0)[:n]
    weight = weight * block_scale.repeat_interleave(_FP8_BLOCK, 1)[:, :k]
    fp8 = torch.float8_e4m3fn
    groups = x.bfloat16().to(x.dtype).unflatten(-1, (-1, _FP8_BLOCK))
    group_scale = groups.abs().amax(-1, keepdim=True) / torch.finfo(fp8).max
    group_scale = group_scale.clamp(min=torch.finfo(torch.float32).tiny)
    x = ((groups / group_scale).to(fp8).to(x.dtype) * group_scale).flatten(-2)
    return x @ weight.T


class DeepseekV2Fp8MoeReference(OpReference):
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
        num_expert_group,
        topk_group,
        renormalize,
        routed_scaling_factor,
        **_,
    ):
        """On hidden_states, each token's routed experts (_grouped_routed) and the shared one
        (the last slot) at weight 1, both linears of each expert an fp8 one. Rounding points:
        the router's logits round to hidden_states' dtype, bf16; each linear's input rounds to
        bf16, then to fp8 per 1 x 128 group (fp8_linear)."""
        x = hidden_states.float()
        logits = rounded_to_bfloat16(x @ router_weight.float().T)
        ids, weights = _grouped_routed(
            logits,
            correction_bias.float(),
            topk,
            num_expert_group,
            topk_group,
            renormalize,
            routed_scaling_factor,
        )
        ids, weights = _with_shared_slot(ids, weights, router_weight.shape[0])

        def mlp(rows, e):
            gate, up = fp8_linear(rows, w1[e].float(), w1_scale[e].float()).chunk(2, dim=-1)
            return fp8_linear(torch.nn.functional.silu(gate) * up, w2[e].float(), w2_scale[e].float())

        return {"out": _experts(x, ids, weights, mlp).to(hidden_states.dtype)}


# ---- deepseek_v2_fp8_moe_front ------------------------------------------------------------------------------

_SORTED = ("sorted_token_ids", "sorted_weights", "sorted_expert_ids", "num_valid_ids")
# a kernel sums the router's logits in fp32 in its own order before rounding them to bf16: where the fp32 sum
# lies this close (relative) to the midpoint of two bf16 values, it may round to either
_LOGIT_SLACK = 2.0**-14
# tokens with more ambiguous logits among their chosen experts are held to the reference's routing
_MAX_AMBIGUOUS = 4


def per_1x128_fp8(x):
    """aiter's per-1x128 dynamic fp8 quant of x (bf16 rows): (fp8 rows, fp32 scale of each 128 columns). Rounding
    points: scale = max(amax, 1e-10) * fp32(1 / 448), its fp32 reciprocal, x times it, rounded to nearest even."""
    groups = x.float().unflatten(-1, (-1, _FP8_BLOCK))
    amax = groups.abs().amax(-1, keepdim=True).clamp(min=1e-10)
    scale = amax * torch.tensor(1.0 / 448.0, dtype=torch.float32)
    inv = torch.ones_like(scale) / scale
    return (groups * inv).to(torch.float8_e4m3fn).flatten(-2), scale.squeeze(-1)


def _front_logits(hidden_states, router_weight):
    """The router's logits as fp32 sums (in float64, then rounded once) and at bf16, as F.linear returns them."""
    exact = (hidden_states.double() @ router_weight.double().T).float()
    return exact, rounded_to_bfloat16(exact)


def _front_routing(logits, bias, topk, routed_scaling_factor, n_valid):
    """Each token's topk experts by sigmoid(logits) + bias, the lower first among equals, ascending; their
    sigmoids over their fp32 sum times routed_scaling_factor; rows from n_valid on expert 0 at weight 0."""
    sig = torch.sigmoid(logits)
    ids = _first_largest(sig + bias, topk).sort(dim=-1).values
    weights = sig.gather(-1, ids)
    weights = weights / weights.sum(dim=-1, keepdim=True) * routed_scaling_factor
    padded = torch.arange(ids.shape[0], device=ids.device) >= n_valid
    return ids.masked_fill(padded[:, None], 0).int(), weights.masked_fill(padded[:, None], 0.0)


def ep_sort(topk_ids, topk_weights, n_routed, ep_rank, ep_size, block_m, n_valid, sort_rows):
    """aiter's moe_sorting at block_m of the routes of rank ep_rank's experts (sglang's expert mask), rows from
    n_valid on left out: each local expert's routes in token order from a multiple of block_m on, padding rows
    (n_tokens | topk << 24, weight 0) up to the next; arrays of sort_rows rows, padding past the rows in use."""
    n_tokens, topk = topk_ids.shape
    device = topk_ids.device
    n_local = n_routed // ep_size
    local = topk_ids.long() - ep_rank * n_local
    is_mine = (local >= 0) & (local < n_local)
    is_mine &= (torch.arange(n_tokens, device=device) < n_valid)[:, None]
    tokens, slots = is_mine.nonzero(as_tuple=True)  # token-major: each expert's routes in token order
    experts = local[tokens, slots]
    order = torch.argsort(experts, stable=True)
    tokens, slots, experts = tokens[order], slots[order], experts[order]
    counts = torch.bincount(experts, minlength=n_local)
    blocks = (counts + block_m - 1) // block_m
    first_row = (torch.cumsum(blocks, 0) - blocks) * block_m
    place = torch.arange(experts.numel(), device=device) - (torch.cumsum(counts, 0) - counts)[experts]
    rows = first_row[experts] + place
    ids = torch.full((sort_rows,), n_tokens | topk << 24, dtype=torch.int32, device=device)
    ids[rows] = (tokens | slots << 24).int()
    weights = torch.zeros(sort_rows, dtype=torch.float32, device=device)
    weights[rows] = topk_weights[tokens, slots]
    block_experts = torch.zeros(sort_rows // block_m, dtype=torch.int32, device=device)
    in_use = int(blocks.sum())
    block_experts[:in_use] = torch.repeat_interleave(torch.arange(n_local, device=device), blocks).int()
    num_valid = torch.tensor([in_use * block_m, n_tokens], dtype=torch.int32, device=device)
    return dict(zip(_SORTED, (ids, weights, block_experts, num_valid), strict=True))


def _bf16_neighbours(exact):
    """(lower, upper) bf16 values a kernel's fp32 sum of the logits may round to: both of the reference's two
    neighbours where its sum lies within _LOGIT_SLACK of their midpoint, else its own rounding twice."""
    rounded = rounded_to_bfloat16(exact)
    down = (exact.view(torch.int32) & ~0xFFFF).view(torch.float32)  # toward zero
    up = (down.view(torch.int32) + 0x10000).view(torch.float32)  # away from zero
    mid = (down.double() + up.double()) / 2
    near = ((exact.double() - mid).abs() <= _LOGIT_SLACK * exact.double().abs()) & torch.isfinite(up)
    lo = torch.where(near, torch.minimum(down, up), rounded)
    hi = torch.where(near, torch.maximum(down, up), rounded)
    return lo, hi


def _accepted_routing(outputs, expected):
    """``expected`` with, token by token, the kernel's routing where its logits may have rounded apart from the
    reference's (``_bf16_neighbours``): its experts the topk of some choice of each logit among its neighbours
    (the lower expert first among equal values), its weights those of that choice within the error bound."""
    exact, bias = expected["_exact_logits"], expected["_bias"]
    routing = expected["_routing"].tolist()
    topk, rsf, n_valid = int(routing[0]), routing[1], int(routing[2])
    lo, hi = _bf16_neighbours(exact)
    ids, weights = outputs["topk_ids"], outputs["topk_weights"]
    accepted_ids, accepted_weights = expected["topk_ids"].clone(), expected["topk_weights"].clone()
    differs = (ids != expected["topk_ids"]).any(-1) | ~torch.isclose(
        weights, expected["topk_weights"], rtol=1e-5, atol=1e-6
    ).all(-1)
    differs &= torch.arange(ids.shape[0], device=ids.device) < n_valid
    for t in differs.nonzero().flatten().tolist():
        row_ids = ids[t].long()
        if bool(((row_ids < 0) | (row_ids >= exact.shape[-1])).any()) or row_ids.unique().numel() != topk:
            continue
        ambiguous = (lo[t] != hi[t]).nonzero().flatten()
        if ambiguous.numel() == 0 or ambiguous.numel() > _MAX_AMBIGUOUS:
            continue
        for choice in range(1 << ambiguous.numel()):
            logits = lo[t].clone()
            for b, e in enumerate(ambiguous.tolist()):
                if choice >> b & 1:
                    logits[e] = hi[t][e]
            cand_ids, cand_w = _front_routing(logits[None], bias, topk, rsf, 1)
            if (
                torch.equal(cand_ids[0].long(), row_ids)
                and torch.isclose(weights[t], cand_w[0], rtol=1e-5, atol=1e-6).all()
            ):
                accepted_ids[t], accepted_weights[t] = cand_ids[0], cand_w[0]
                break
    return {**expected, "topk_ids": accepted_ids, "topk_weights": accepted_weights}


class DeepseekV2Fp8MoeFrontReference(OpReference):
    def reference(
        self,
        *,
        hidden_states,
        router_weight,
        correction_bias,
        topk_ids,
        sorted_token_ids,
        ep_size,
        block_m,
        ep_rank=0,
        routed_scaling_factor=2.5,
        num_token_non_padded=None,
        **_,
    ):
        """The routing (_front_routing of the bf16 logits), aiter's sort of this rank's routes (ep_sort), moe_out
        zero and the per-1x128 quant of hidden_states (per_1x128_fp8); and what the check reads besides: the
        logits' fp32 sums, the bias and (topk, routed_scaling_factor, the rows not padded)."""
        n_tokens = hidden_states.shape[0]
        topk = topk_ids.shape[1]
        n_valid = n_tokens if num_token_non_padded is None else min(int(num_token_non_padded[0]), n_tokens)
        exact, logits = _front_logits(hidden_states, router_weight)
        bias = correction_bias.float()
        ids, weights = _front_routing(logits, bias, topk, routed_scaling_factor, n_valid)
        n_routed = router_weight.shape[0]
        sort_rows = sorted_token_ids.numel()
        x_fp8, x_scale = per_1x128_fp8(hidden_states)
        return {
            "topk_ids": ids,
            "topk_weights": weights,
            "x_fp8": x_fp8,
            "x_scale": x_scale,
            "moe_out": torch.zeros_like(hidden_states),
            **ep_sort(ids, weights, n_routed, int(ep_rank), ep_size, block_m, n_valid, sort_rows),
            "_exact_logits": exact,
            "_bias": bias,
            "_routing": torch.tensor(
                [topk, routed_scaling_factor, n_valid, ep_rank, ep_size, block_m], dtype=torch.float64
            ),
        }

    def check(self, outputs, expected, schema):
        """The routing against the reference's where the kernel's logits may have rounded apart from it
        (``_accepted_routing``); the sort against ep_sort of the kernel's own routing, since the experts read
        both, its rows past those in use not compared; the rest as the contract bounds them."""
        expected = _accepted_routing(outputs, expected)
        topk, _, n_valid, ep_rank, ep_size, block_m = expected["_routing"].tolist()
        ids = outputs["topk_ids"].clamp(0, expected["_bias"].shape[0] - 1)
        sort = ep_sort(
            ids,
            outputs["topk_weights"],
            expected["_bias"].shape[0],
            int(ep_rank),
            int(ep_size),
            int(block_m),
            int(n_valid),
            outputs["sorted_token_ids"].numel(),
        )
        in_use = int(sort["num_valid_ids"][0])
        for name in ("sorted_token_ids", "sorted_weights"):
            sort[name][in_use:] = outputs[name][in_use:]
        sort["sorted_expert_ids"][in_use // int(block_m) :] = outputs["sorted_expert_ids"][
            in_use // int(block_m) :
        ]
        return super().check(outputs, {**expected, **sort}, schema)
