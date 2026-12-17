#!/usr/bin/env python
# Copyright 2026 KarLex AI, Inc. Licensed under the Apache License, Version 2.0.
"""Bias-matched decoding (BMD) on SealKV's own KL harness: uncorrected against corrected on one attention path.

SealKV (github.com/Dao-AILab/sealkv-kv-quant-inference, Apache-2.0, Copyright 2026 The SealKV Authors) is imported,
not copied: its benchmarks/kld/harness.py (streaming hook, piece schedule, KLDStats, data loader) and arms.py run
unchanged. In the corrected modes this file adds:
- payload de-shrink of every sealed K/V block: x^ = mu^ + payload / g (the block mean mu^ untouched);
- the per-key logit term -0.5 c^2 ||q_h||^2 gamma_k step_t^2 for sealed keys, through a registered attention function
  that adds it to the SDPA mask (step_t kept per cached token and KV head);
- constants g, gamma from SealKV's own codec on N(0, 1) rows by the general formula
  (g = <r, r^> / <r, r>, gamma = (E r^2_hat / g^2 - E r^2) / E step^2), per width and role.
step: the per-token multiplier of the codebook value (reference quantizer: std / 2 of the mean-subtracted row;
served codec: its stored bf16 scale).
Mode "off" runs the arm exactly as SealKV's run_kld.run_arm does (check: identical KL to run_kld.py's JSON).

Modes: off (SealKV's arm), on_same (BMD), null_same and nullf_same (controls with the correction set to the identity),
konly_same and vonly_same (key part or value part only), gonly_same and jonly_same (de-shrink only, logit term only),
bf16_path (identity blocks: the rotation and streaming path without quantization), and on / null (BMD and its control
through an attention function registered without SDPA's mask function; the paper's same-path results use *_same).

Run inside SealKV's own environment, on an unmodified checkout at commit 37c72bb1 (WIKITEXT is the wiki.test.raw
that SealKV's benchmarks/kld/fetch_wikitext2.py writes):
  python eval/sealkv_kl_bmd.py --sealkv /path/to/sealkv --model Qwen/Qwen3-8B \
      --wikitext WIKITEXT --arm CPTC_K4V2_full_nvfp4 \
      --modes off on_same null_same --official-json out/q8/CPTC_K4V2_full_nvfp4.json --out out.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def setup_paths(root):
    sys.path.insert(0, os.path.join(root, "benchmarks", "kld"))
    sys.path.insert(0, root)
    sys.path.insert(0, HERE)  # this folder, for bmd_stats


class CorrState:
    """Per-chunk state: step^2 of sealed keys per layer [B, Hkv, n_ctx], block counters per (layer, role)."""

    def __init__(self, n_ctx, sink):
        self.n_ctx, self.sink = n_ctx, sink
        self.reset()

    def reset(self):
        self.k_step2 = {}
        self.next_row = {}

    def take_rows(self, layer, role, n):
        r0 = self.next_row.get((layer, role), self.sink)
        self.next_row[(layer, role)] = r0 + n
        return r0


NULL = {"K": {"g": 1.0, "gamma": 0.0}, "V": {"g": 1.0, "gamma": 0.0}}


def set_impl(model, name):
    try:
        model.set_attn_implementation(name)
    except Exception:
        pass
    model.config._attn_implementation = name


class SignsFirstRotation:
    """Randomised Hadamard with SealKV's balanced seed signs applied before the transform:
    apply(x) = (x * s) @ Hw = x @ (diag(s) Hw); inverse(y) = y @ (Hw diag(s)). Same fp32 arithmetic and dtype handling
    as sealkv.rotation.rotate / unrotate (SealKV itself uses x @ (Hw diag(s)) = (x @ Hw) * s)."""

    def __init__(self, head_dim: int, seed: int = 0):
        from sealkv.rotation import balanced_signs, walsh_hadamard
        hw = walsh_hadamard(head_dim)
        s = balanced_signs(head_dim, seed)
        self.H = (s[:, None] * hw).contiguous()
        self.H_inv = (hw * s[None, :]).contiguous()
        self.head_dim, self.seed = head_dim, seed

    def apply(self, x):
        return (x.to(torch.float32) @ self.H.to(x.device)).to(x.dtype)

    def inverse(self, x):
        return (x.to(torch.float32) @ self.H_inv.to(x.device)).to(x.dtype)


def find_arm(arms_mod, name):
    for p in arms_mod.PRESETS:
        for a in arms_mod.arms_for(p):
            if a.name == name:
                return a
    raise SystemExit(f"unknown arm {name}")


# ----------------------------------------------------------------------------- codec pieces (reference + served)
def ref_codec(name, head_dim):
    """(spec, k_quantizer, v_quantizer) of a reference-quantizer arm, built as SealKV's arms.py builds it. INT ablation
    arms return ("int", bits) markers (SealKV's int_block_rotated with an FP32 block mean)."""
    import re
    from types import SimpleNamespace
    from sealkv_hf.spec import SimSpec, build_kv_quantizer_pair, legacy_kvgrid_to_sim_spec
    m = re.match(r"^INT(\d)_(RHT|noRHT)_fp32mean$", name)
    if m:
        b = int(m.group(1))
        return SimpleNamespace(mean="fp32", int_bits=b), ("int", b), ("int", b)
    m = re.match(r"^CPTC_K(\d)V(\d)_(RHT|noRHT)_fp32mean$", name)
    if m:
        spec = SimSpec(K=int(m.group(1)), V=int(m.group(2)), sink=128, window=256, block=16, mean="fp32",
                       rot="rht" if m.group(3) == "RHT" else "none")
    else:
        spec = legacy_kvgrid_to_sim_spec(name)
    k_q, v_q = build_kv_quantizer_pair(spec, head_dim=head_dim)
    return spec, k_q, v_q


def ref_roundtrip(q, block, mean_fmt, block_mean=True):
    """SealKV's reference block round trip, split: returns (out as SealKV returns it, mu^ fp32 or None, step fp32)."""
    if isinstance(q, tuple) and q[0] == "int":  # SealKV's INT ablation codec (absmax per row), step = its row scale
        from sealkv_hf.ablation_codecs import int_block_rotated
        bits = q[1]
        out = int_block_rotated(block, block_mean=block_mean, bits=bits)
        xh = block.to(torch.float32)
        mu = xh.mean(dim=2, keepdim=True) if block_mean else None
        base = xh - mu if block_mean else xh
        step = base.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / ((1 << (bits - 1)) - 1)
        return out, mu, step
    from sealkv_hf.block_codec import _cptc_block_rotated, quantize_mean
    out = _cptc_block_rotated(q, block, block_mean=block_mean, mean_fmt=mean_fmt)
    xh = block.to(torch.float32)
    mu = quantize_mean(xh.mean(dim=2, keepdim=True), mean_fmt) if block_mean else None
    base = xh - mu if block_mean else xh
    step = base.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-12) / 2.0
    return out, mu, step


def served_roundtrip(block, cb):
    """SealKV's served codec (sealkv.codec) on a [B, H, 16, D] block: (x^ fp32, mu^ fp32 [B,H,1,D], step [B,H,16,1])."""
    from sealkv import codec
    B_, H_, Bt, d = block.shape
    x = block.reshape(B_, H_, 1, Bt, d)
    s = codec.seal_blocks(x, cb)
    xh = codec.dequant_blocks(s["codes"], s["scale"], s["u"], s["mus"], cb)
    mu = codec.mean_from_int4(s["u"], s["mus"])
    return (xh.reshape(B_, H_, Bt, d), mu.reshape(B_, H_, 1, d),
            s["scale"].to(torch.float32).reshape(B_, H_, Bt, 1))


@torch.no_grad()
def gaussian_constants(arm_name, head_dim, n_rows=32768, seed=1234):
    """g, gamma per role from SealKV's own codec on N(0, 1) rows (general formula; payload only)."""
    gen = torch.Generator(device="cuda").manual_seed(seed)
    out = {}
    if arm_name == "sealkv_exact_k4":
        from sealkv.codebook import load_codebook
        cb = load_codebook().to("cuda")
        x = torch.randn(1, n_rows // 16, 16, head_dim, generator=gen, device="cuda")
        xh, mu, step = served_roundtrip(x, cb)
        r, rh = x - mu, xh - mu
        for role in ("K", "V"):
            out[role] = _formula(r, rh, step)
        return out
    spec, k_q, v_q = ref_codec(arm_name, head_dim)
    for role, q in (("K", k_q), ("V", v_q)):
        r = torch.randn(1, 1, n_rows, head_dim, generator=gen, device="cuda")
        rh, _, step = ref_roundtrip(q, r, spec.mean, block_mean=False)
        out[role] = _formula(r, rh.to(torch.float32), step)
    return out


def _formula(r, rh, step):
    s2 = float(r.pow(2).mean())
    g = float((r * rh).mean()) / s2
    gamma = (float(rh.pow(2).mean()) / g ** 2 - s2) / float(step.pow(2).mean())
    return {"g": g, "gamma": gamma, "mse": float((rh - r).pow(2).mean()), "step2": float(step.pow(2).mean()),
            "n_rows": int(r.numel() // r.shape[-1])}


def corr_block_fn(arm_name, head_dim, consts, state):
    """quant_block_fn with the payload de-shrink; records step^2 of sealed keys in `state`."""
    if arm_name == "sealkv_exact_k4":
        from sealkv.codebook import load_codebook
        cb = load_codebook()

        def fn(block, role, layer_idx=0):
            xh, mu, step = served_roundtrip(block, cb.to(block.device))
            g = consts[role]["g"]
            y = xh.to(block.dtype) if g == 1.0 else (mu + (xh - mu) / g).to(block.dtype)
            _record(state, block, role, layer_idx, step)
            return y
        return fn
    spec, k_q, v_q = ref_codec(arm_name, head_dim)

    def fn(block, role, layer_idx=0):
        q = k_q if role == "K" else v_q
        out, mu, step = ref_roundtrip(q, block, spec.mean)
        g = consts[role]["g"]
        # g == 1: return SealKV's own output (no fp32 round trip), so a gamma-only mode changes only the logits
        y = out if g == 1.0 else (mu + (out.to(torch.float32) - mu) / g).to(block.dtype)
        _record(state, block, role, layer_idx, step)
        return y
    return fn


def _record(state, block, role, layer_idx, step):
    n = block.shape[2]
    r0 = state.take_rows(layer_idx, role, n)
    if role != "K":
        return
    B_, H_ = block.shape[:2]
    t = state.k_step2.get(layer_idx)
    if t is None:
        t = torch.zeros(B_, H_, state.n_ctx, device=block.device, dtype=torch.float32)
        state.k_step2[layer_idx] = t
    t[:, :, r0:r0 + n] = step[..., 0].pow(2)


def make_attention_same(state, gamma_k, zero_term: bool = False):
    """Attention for the *_same modes: registered together with transformers' sdpa_mask, so it
    receives exactly the mask the "sdpa" implementation receives. With gamma_k == 0, or for a layer without sealed
    keys, it calls transformers' sdpa_attention_forward with the untouched arguments (bit-identical to "off");
    otherwise it adds the logit term to that mask (bool masks become 0 / -inf floats first)."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    def attn(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kw):
        st = state.k_step2.get(module.layer_idx)
        if st is None or (gamma_k == 0.0 and not zero_term):  # zero_term (nullf_same): no early return
            return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kw)
        kw.pop("is_causal", None)
        B_, Hq, Q, D = query.shape
        K = key.shape[2]
        c = scaling if scaling is not None else D ** -0.5
        if attention_mask is None:
            qi = torch.arange(Q, device=query.device).view(-1, 1) + (K - Q)
            kj = torch.arange(K, device=query.device).view(1, -1)
            m = torch.zeros(1, 1, Q, K, device=query.device).masked_fill(kj > qi, float("-inf"))
        elif attention_mask.dtype == torch.bool:
            m = torch.zeros(attention_mask.shape, device=query.device).masked_fill(~attention_mask, float("-inf"))[..., :K]
        else:
            m = attention_mask[..., :K].to(torch.float32)
        s2 = st[:, :, :K].repeat_interleave(Hq // st.shape[1], dim=1)
        m = m + ((0.0 if zero_term else 1.0) * (-0.5 * c * c * gamma_k)) * query.to(torch.float32).pow(2).sum(-1).unsqueeze(-1) \
            * s2.unsqueeze(-2)
        return sdpa_attention_forward(module, query, key, value, m.to(query.dtype), dropout=dropout, scaling=scaling,
                                      is_causal=False, **kw)
    return attn


def register_same(name, fn):
    from transformers import AttentionInterface
    from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
    AttentionInterface.register(name, fn)
    AttentionMaskInterface.register(name, sdpa_mask)


def make_attention(state, gamma_k):
    """SDPA with the logit term added to the mask (sealed keys only)."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    def attn(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kw):
        kw.pop("is_causal", None)
        layer = module.layer_idx
        B_, Hq, Q, D = query.shape
        K = key.shape[2]
        c = scaling if scaling is not None else D ** -0.5
        st = state.k_step2.get(layer)
        if attention_mask is None:
            qi = torch.arange(Q, device=query.device).view(-1, 1) + (K - Q)
            kj = torch.arange(K, device=query.device).view(1, -1)
            m = torch.zeros(Q, K, device=query.device, dtype=torch.float32).masked_fill(kj > qi, float("-inf"))
            m = m.view(1, 1, Q, K)
        elif attention_mask.dtype == torch.bool:
            m = torch.zeros(attention_mask.shape, device=query.device, dtype=torch.float32).masked_fill(
                ~attention_mask, float("-inf"))[..., :K]
        else:
            m = attention_mask[..., :K].to(torch.float32)
        if st is not None:
            g = Hq // st.shape[1]
            s2 = st[:, :, :K].repeat_interleave(g, dim=1)  # [B, Hq, K]
            qn2 = query.to(torch.float32).pow(2).sum(-1)  # [B, Hq, Q]
            m = m + (-0.5 * c * c * gamma_k) * qn2.unsqueeze(-1) * s2.unsqueeze(-2)
        return sdpa_attention_forward(module, query, key, value, m.to(query.dtype), dropout=dropout,
                                      scaling=scaling, is_causal=False, **kw)
    return attn


# ----------------------------------------------------------------------------- self-test (GPU, tiny)
@torch.no_grad()
def selftest(arms_mod, head_dim=128):
    torch.manual_seed(0)
    ok = True
    for name in ("CPTC_K4V4_full_nvfp4", "CPTC_K4V2_full_nvfp4", "sealkv_exact_k4", "CPTC_K4V4_RHT_fp32mean",
                 "CPTC_K2V2_noRHT_fp32mean", "INT4_RHT_fp32mean", "INT2_noRHT_fp32mean", "CPTC_K2V2_full_nvfp8"):
        arm = find_arm(arms_mod, name)
        fn, _ = arm.instantiate()
        st = CorrState(4096, 128)
        ones = {"K": {"g": 1.0, "gamma": 0.0}, "V": {"g": 1.0, "gamma": 0.0}}
        cfn = corr_block_fn(name, head_dim, ones, st)
        blk = (torch.randn(1, 8, 16, head_dim, device="cuda") * 2 + 1).to(torch.bfloat16)
        for role in ("K", "V"):
            a, b = fn(blk, role, 0), cfn(blk, role, 0)
            same = torch.equal(a, b)
            ok &= same
            print(f"{name} {role}: corr fn with g=1 == official fn: {same} (max diff {float((a.float() - b.float()).abs().max()):.3e})")
    print("SELFTEST", "PASS" if ok else "FAIL", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sealkv", required=True, help="SealKV checkout root")
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--arm")
    ap.add_argument("--modes", nargs="+", default=["off", "on"])
    ap.add_argument("--wikitext")
    ap.add_argument("--n-ctx", type=int, default=4096)
    ap.add_argument("--n-chunks", type=int, default=32)
    ap.add_argument("--official-json", default=None)
    ap.add_argument("--out")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--sink", type=int, default=None, help="override of SealKV's sink (default arms.SINK = 128)")
    ap.add_argument("--window", type=int, default=None, help="override of SealKV's window (default arms.WINDOW = 256)")
    ap.add_argument("--signs-first", action="store_true",
                    help="randomised Hadamard with SealKV's seed-0 signs applied BEFORE the transform: x -> (x * s) @ Hw "
                         "(SealKV applies them after: x @ Hw * s)")
    a = ap.parse_args()
    setup_paths(a.sealkv)
    import arms as arms_mod
    import harness as H
    if a.selftest:
        sys.exit(0 if selftest(arms_mod) else 1)
    from transformers import AttentionInterface, AutoModelForCausalLM, AutoTokenizer
    arm = find_arm(arms_mod, a.arm)
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda:0")
    model.eval()
    chunks = H.load_wikitext2_tokens(tok, a.wikitext, a.n_ctx, a.n_chunks)
    first, last, n_scored = H.scored_positions(a.n_ctx)
    consts = gaussian_constants(a.arm, arms_mod.HEAD_DIM)
    print("constants", consts, flush=True)
    sink = a.sink if a.sink is not None else arms_mod.SINK
    window = a.window if a.window is not None else arms_mod.WINDOW
    state = CorrState(a.n_ctx, sink)
    AttentionInterface.register("sealkv_corr_sdpa", make_attention(state, consts["K"]["gamma"]))
    AttentionInterface.register("sealkv_null_sdpa", make_attention(state, 0.0))
    register_same("sealkv_on_same", make_attention_same(state, consts["K"]["gamma"]))
    register_same("sealkv_null_same", make_attention_same(state, 0.0))
    register_same("sealkv_nullf_same", make_attention_same(state, consts["K"]["gamma"], zero_term=True))
    register_same("sealkv_jonly_same", make_attention_same(state, consts["K"]["gamma"]))
    stats = {m: H.KLDStats() for m in a.modes}
    eligible = max(0, (16 * ((4096 - window) // 16) - sink) // 16) if 4096 > window else 0  # blocks per role per layer per chunk
    sealed = {m: {} for m in a.modes}

    def counted(f, m):
        def g(block, role, layer_idx=0):
            sealed[m][(layer_idx, role)] = sealed[m].get((layer_idx, role), 0) + 1
            return f(block, role, layer_idx)
        return g
    sf_rot = SignsFirstRotation(arms_mod.HEAD_DIM, 0) if a.signs_first else None
    per_chunk = {m: [] for m in a.modes}
    t0 = time.time()
    for i, c in enumerate(chunks):
        logp_ref = H.chunk_logprobs_streamed(model, c, first).cpu().to(model.device)
        targets = c[first + 1:].to(model.device)
        for m in a.modes:
            state.reset()
            if m == "off":
                fn, rot = arm.instantiate()
                impl = "sdpa"
            elif m == "null_same":  # official block function, attention with the sdpa mask, no term: must equal off
                fn, rot = arm.instantiate()
                impl = "sealkv_null_same"
            elif m == "bf16_path":  # path noise floor: rotation + streaming hook, no quantization (identity blocks)
                _, rot = arm.instantiate()
                fn = lambda block, role, layer_idx=0: block  # noqa: E731
                impl = "sdpa"
            elif m in ("konly_same", "vonly_same"):  # split: keys only (de-shrink + logit term) / values only
                _, rot = arm.instantiate()
                kc = {"K": consts["K"], "V": {"g": 1.0, "gamma": 0.0}} if m == "konly_same" else \
                    {"K": {"g": 1.0, "gamma": 0.0}, "V": consts["V"]}
                fn = corr_block_fn(a.arm, arms_mod.HEAD_DIM, kc, state)
                impl = "sealkv_on_same" if m == "konly_same" else "sealkv_null_same"
            elif m in ("gonly_same", "jonly_same"):  # exploratory: de-shrink only / logit term only
                _, rot = arm.instantiate()
                gk = {"K": {"g": consts["K"]["g"], "gamma": 0.0}, "V": {"g": consts["V"]["g"], "gamma": 0.0}}
                fn = corr_block_fn(a.arm, arms_mod.HEAD_DIM, gk if m == "gonly_same" else NULL, state)
                impl = "sealkv_null_same" if m == "gonly_same" else "sealkv_jonly_same"
            elif m == "nullf_same":  # on_same's float-mask path with the term x 0.0, payload uncorrected
                _, rot = arm.instantiate()
                fn = corr_block_fn(a.arm, arms_mod.HEAD_DIM, NULL, state)
                impl = "sealkv_nullf_same"
            elif m == "on_same":  # correction, attention receiving the sdpa mask plus the logit term
                _, rot = arm.instantiate()
                fn = corr_block_fn(a.arm, arms_mod.HEAD_DIM, consts, state)
                impl = "sealkv_on_same"
            else:  # "on": the correction; "null": same path with g = 1, gamma = 0 (measures the path itself)
                _, rot = arm.instantiate()
                cc = consts if m == "on" else NULL
                fn = corr_block_fn(a.arm, arms_mod.HEAD_DIM, cc, state)
                impl = "sealkv_corr_sdpa" if m == "on" else "sealkv_null_sdpa"
            fn = counted(fn, m)
            if sf_rot is not None:
                rot = sf_rot
            set_impl(model, impl)
            with H.install_swbms_streaming(model, arms_mod.HEAD_DIM, fn, rot, window=window,
                                           block_size=arms_mod.BLOCK, sink=sink):
                logp_q = H.chunk_logprobs_streamed(model, c, first)
            set_impl(model, "sdpa")
            n0 = len(stats[m].kld)
            stats[m].update(logp_ref, logp_q, targets)
            per_chunk[m].append(float(np.mean(stats[m].kld[n0:])))
            del logp_q
        torch.cuda.empty_cache()
        print(f"chunk {i}: " + " ".join(f"{m} {1e3 * per_chunk[m][-1]:.4f}" for m in a.modes)
              + f" ({time.time() - t0:.0f}s)", flush=True)
    res = {m: stats[m].report() for m in a.modes}
    n_ch = len(chunks)
    for m in a.modes:  # sealed fraction: blocks sealed / blocks eligible, per layer and role
        frac = {f"{l}{r}": c / (eligible * n_ch) for (l, r), c in sorted(sealed[m].items())} if eligible else {}
        res[m]["sealed_fraction"] = {"eligible_blocks_per_layer_role_chunk": eligible, "per_layer_role": frac,
                                     "min": min(frac.values()) if frac else 0.0, "n_layer_roles": len(frac)}
        if not frac or min(frac.values()) <= 0:
            raise SystemExit(f"mode {m}: a compressed layer sealed no block (sealed fraction 0)")
        print(f"{m}: sealed fraction min {min(frac.values()):.4f} over {len(frac)} layer-roles", flush=True)
    for m in a.modes:
        res[m]["kl_chunk"] = per_chunk[m]
    if a.official_json and os.path.exists(a.official_json) and "off" in res:
        off = json.load(open(a.official_json))
        res["off"]["official_mean_kld"] = off["mean_kld"]
        res["off"]["matches_official_exactly"] = res["off"]["mean_kld"] == off["mean_kld"]
        res["off"]["abs_diff_vs_official"] = abs(res["off"]["mean_kld"] - off["mean_kld"])
    if "nullf_same" in res and "off" in res:
        res["nullf_same"]["equals_off_per_chunk"] = [x == y for x, y in zip(per_chunk["nullf_same"], per_chunk["off"])]
        res["nullf_same"]["bit_identical_to_off"] = all(res["nullf_same"]["equals_off_per_chunk"])
        print("nullf_same bit-identical to off:", res["nullf_same"]["bit_identical_to_off"], flush=True)
    if "null_same" in res and "off" in res:
        res["null_same"]["equals_off_per_chunk"] = [x == y for x, y in zip(per_chunk["null_same"], per_chunk["off"])]
        res["null_same"]["bit_identical_to_off"] = all(res["null_same"]["equals_off_per_chunk"])
        print("null_same bit-identical to off:", res["null_same"]["bit_identical_to_off"], flush=True)
    for mm in ("on", "null", "on_same", "null_same", "gonly_same", "jonly_same",
               "konly_same", "vonly_same", "bf16_path", "nullf_same"):
        if mm not in res or "off" not in res:
            continue
        from bmd_stats import paired_cluster_bootstrap
        x, y = np.array(per_chunk[mm]), np.array(per_chunk["off"])
        ci = paired_cluster_bootstrap(x, y, B=10000, seed=0)
        mb = float(y.mean())
        res[mm]["vs_off"] = {"diff": ci.estimate, "diff_lo": ci.lo, "diff_hi": ci.hi, "rel": ci.estimate / mb,
                               "rel_lo": ci.lo / mb, "rel_hi": ci.hi / mb, "n_units": ci.n_items, "n_boot": ci.B,
                               "method": f"bmd_stats.paired_cluster_bootstrap ({ci.method}), chunks"}
    for m in a.modes:
        r = res[m]
        extra = ""
        if "matches_official_exactly" in r:
            extra += f"  official {r['official_mean_kld']:.6e} exact={r['matches_official_exactly']}"
        if "vs_off" in r:
            v = r["vs_off"]
            extra += f"  vs off {100 * v['rel']:+.2f}% [{100 * v['rel_lo']:+.2f}, {100 * v['rel_hi']:+.2f}]"
        print(f"{a.arm} {m}: mean_kld x1e3 {1e3 * r['mean_kld']:.4f}{extra}", flush=True)
    import subprocess
    commit = subprocess.run(["git", "-C", a.sealkv, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"argv": sys.argv, "sealkv_commit": commit, "model": a.model, "arm": a.arm, "sink": sink, "window": window, "signs_first": bool(a.signs_first), "constants": consts,
                   "torch": torch.__version__, "results": res, "wall_s": time.time() - t0}, f, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
