#!/usr/bin/env python3
"""Quick test: is a looped-LM loop a convergent 'bounce', and does asynchronous
(chaotic) relaxation reach the same answer as synchronous loops?

Model: ByteDance/Ouro-1.4B (24 shared layers, trained with 4 loops).
Loop operator F(h) = final_norm(layers(h)), exactly as in Ouro's forward().

Tests on WikiText-2 windows:
  1. Synchronous iteration past the trained depth (T = 1..12): NLL, step size
     ||h_{t+1}-h_t|| / ||h_t||, and agreement with T=4.
  2. Contraction: empirical Lipschitz ratio ||F(a)-F(b)|| / ||a-b|| for nearby
     states around the T=4 fixed point.
  3. Asynchronous relaxation: each round, only a random subset of positions is
     updated; the others keep stale states, so updated positions read a mix of
     fresh and stale neighbours. Variants:
       - exact4: every position gets exactly 4 updates at random rounds
       - bernoulli p: each position updated with probability p per round
     Compare NLL and top-1 agreement against synchronous T=4.

Needs transformers==4.55 (Ouro remote code). Run with CUDA_VISIBLE_DEVICES=0.
"""
from __future__ import annotations

import argparse
import json
import math
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

MODEL = "ByteDance/Ouro-1.4B"
TEXT_URL = "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/test.txt"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, default=16)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--max-sync", type=int, default=12)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--output", default="looped/results/async_relax.json")
    args = ap.parse_args()

    cfg = AutoConfig.from_pretrained(MODEL, trust_remote_code=True)
    cfg.pad_token_id = cfg.eos_token_id
    cfg.use_cache = False
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, config=cfg, trust_remote_code=True,
        torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    core = model.model

    text = urllib.request.urlopen(TEXT_URL, timeout=30).read().decode()
    ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
    starts = torch.linspace(0, ids.numel() - args.seq_len - 2, args.windows).long()
    batch = torch.stack([ids[s:s + args.seq_len + 1] for s in starts]).cuda()
    x, labels = batch[:, :-1], batch[:, 1:]

    pos_ids = torch.arange(x.shape[1], device="cuda").unsqueeze(0)
    # Same boolean causal mask Ouro's own forward builds (True = may attend).
    L_ = x.shape[1]
    causal = torch.ones(L_, L_, dtype=torch.bool, device="cuda").tril()
    causal = causal.view(1, 1, L_, L_).expand(x.shape[0], 1, L_, L_)

    @torch.inference_mode()
    def embed():
        return core.embed_tokens(x)

    emb0 = embed()
    pe = core.rotary_emb(emb0, pos_ids)

    @torch.inference_mode()
    def step(h):
        # One loop, identical to one iteration of Ouro's forward().
        for layer in core.layers[: cfg.num_hidden_layers]:
            h = layer(h, attention_mask=causal, position_ids=pos_ids,
                      past_key_value=None, use_cache=False,
                      position_embeddings=pe, current_ut=0)
        return core.norm(h)

    @torch.inference_mode()
    def score(h):
        logits = model.lm_head(h).float()
        nll = F.cross_entropy(logits.flatten(0, 1), labels.flatten()).item()
        return nll, logits.argmax(-1)

    def rel(a, b):
        return ((a.float() - b.float()).norm() / b.float().norm()).item()

    out = {"model": MODEL, "windows": args.windows, "seq_len": args.seq_len,
           "tokens": labels.numel()}

    # ---------------------------------------------------------------- 1. sync
    h = emb0
    states = []
    for t in range(1, args.max_sync + 1):
        h_new = step(h)
        states.append(h_new)
        h = h_new
    # Sanity: our loop must reproduce Ouro's own 4-loop forward exactly.
    with torch.inference_mode():
        _, ouro_states, _ = core(input_ids=x, use_cache=False)
    out["check_vs_ouro_maxabs"] = [
        (states[t].float() - ouro_states[t].float()).abs().max().item() for t in range(4)]
    print("check vs Ouro forward", out["check_vs_ouro_maxabs"], flush=True)
    ref_nll, ref_pred = score(states[3])  # trained depth T=4
    sync = []
    for t, s in enumerate(states, 1):
        nll, pred = score(s)
        row = {"T": t, "nll": nll, "ppl": math.exp(nll),
               "agree_T4": (pred == ref_pred).float().mean().item()}
        if t > 1:
            row["step_rel"] = rel(states[t - 1], states[t - 2])
        sync.append(row)
        print("sync", row, flush=True)
    out["sync"] = sync

    # ------------------------------------------------------- 2. contraction
    torch.manual_seed(0)
    lips = {}
    h4 = states[3]
    for eps in (1e-2, 1e-1):
        noise = torch.randn_like(h4.float())
        a = h4
        b = (h4.float() + eps * h4.float().norm(dim=-1, keepdim=True) /
             math.sqrt(h4.shape[-1]) * noise).to(h4.dtype)
        lips[str(eps)] = ((step(a).float() - step(b).float()).norm() /
                          (a.float() - b.float()).norm()).item()
    # trajectory ratio: ||h5-h4|| / ||h4-h3||
    traj = [((states[t + 1].float() - states[t].float()).norm() /
             (states[t].float() - states[t - 1].float()).norm()).item()
            for t in range(1, len(states) - 1)]
    out["lipschitz_perturb"] = lips
    out["trajectory_ratio"] = traj
    print("lipschitz", lips, "trajectory", [round(v, 3) for v in traj], flush=True)

    # ------------------------------------------------------- 3. async relax
    B, L, _ = emb0.shape

    def run_async(mask_fn, rounds):
        h = emb0.clone()
        counts = torch.zeros(B, L, device="cuda")
        for r in range(rounds):
            m = mask_fn(r)  # [B, L] bool: who updates this round
            if m.any():
                fh = step(h)
                h = torch.where(m.unsqueeze(-1), fh, h)
                counts += m.float()
        return h, counts

    asyncs = []
    for seed in range(args.seeds):
        g = torch.Generator(device="cuda").manual_seed(seed)

        # exact4: each position picks 4 distinct rounds out of R
        for R in (4, 6, 8, 12):
            keys = torch.rand(B, L, R, device="cuda", generator=g)
            chosen = keys.argsort(-1)[..., :4]
            sched = torch.zeros(B, L, R, dtype=torch.bool, device="cuda")
            sched.scatter_(-1, chosen, True)
            hA, cnt = run_async(lambda r: sched[..., r], R)
            nll, pred = score(hA)
            row = {"variant": "exact4", "rounds": R, "seed": seed,
                   "nll": nll, "ppl": math.exp(nll),
                   "agree_T4": (pred == ref_pred).float().mean().item(),
                   "state_rel_err": rel(hA, h4)}
            asyncs.append(row)
            print("async", row, flush=True)

        # bernoulli p with rounds chosen so expected updates = 4 and = 8
        for p in (0.5, 0.25):
            for exp_updates in (4, 8):
                R = int(round(exp_updates / p))
                hA, cnt = run_async(
                    lambda r: torch.rand(B, L, device="cuda", generator=g) < p, R)
                nll, pred = score(hA)
                row = {"variant": f"bernoulli_p{p}", "rounds": R, "seed": seed,
                       "expected_updates": exp_updates,
                       "mean_updates": cnt.mean().item(),
                       "frac_lt4_updates": (cnt < 4).float().mean().item(),
                       "nll": nll, "ppl": math.exp(nll),
                       "agree_T4": (pred == ref_pred).float().mean().item(),
                       "state_rel_err": rel(hA, h4)}
                asyncs.append(row)
                print("async", row, flush=True)
    out["async"] = asyncs
    out["reference_T4"] = {"nll": ref_nll, "ppl": math.exp(ref_nll)}

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n")
    print("saved", args.output)


if __name__ == "__main__":
    main()
