#!/usr/bin/env python3
"""Asynchronous-relaxation test on Huginn-3.5B (tomg-group-umd/huginn-0125).

Huginn: prelude -> recurrent core with input injection (adapter([x, e])) -> coda,
random initial state, trained with randomized recurrence (mean 32). Same tests as
async_relax.py (Ouro), using Huginn's own step functions:

  1. synchronous T sweep (PPL, top-1 agreement with T=32, per-step displacement)
  2. local Lipschitz ratio near the T=32 state
  3. asynchronous schedules (each position updated with probability p per round,
     or exactly 32 updates at random rounds)
  4. path independence: two different random initial states

Teacher-forced next-token prediction, no KV cache: each step recomputes the core
over the full sequence, so stale (not-updated) positions are visible to updated
ones, as in a fabric.
"""
from __future__ import annotations

import argparse
import json
import math
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "tomg-group-umd/huginn-0125"
TEXT_URL = "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/test.txt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--windows", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=256)
    ap.add_argument("--T", type=int, default=32)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--output", default="looped/results/huginn_async.json")
    args = ap.parse_args()
    torch.set_grad_enabled(False)

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, trust_remote_code=True,
                                                 torch_dtype=torch.bfloat16).cuda().eval()
    text = urllib.request.urlopen(TEXT_URL, timeout=30).read().decode()
    ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids[0]
    starts = torch.linspace(0, ids.numel() - args.seq_len - 2, args.windows).long()
    batch = torch.stack([ids[s:s + args.seq_len + 1] for s in starts]).cuda()
    x, labels = batch[:, :-1], batch[:, 1:]

    e, block_idx0 = model.embed_inputs(x)

    def step(h, t):
        out, _, _ = model.iterate_one_step(e, h, block_idx=block_idx0.clone(), current_step=t)
        return out

    def score(h):
        logits = model.predict_from_latents(h).logits.float()
        nll = F.cross_entropy(logits.flatten(0, 1), labels.flatten()).item()
        return nll, logits.argmax(-1)

    def rel(a, b):
        return ((a.float() - b.float()).norm() / b.float().norm()).item()

    out = {"model": MODEL, "windows": args.windows, "seq_len": args.seq_len,
           "tokens": labels.numel(), "T_ref": args.T}

    torch.manual_seed(0)
    h0 = model.initialize_state(e)

    # sanity: our loop must match Huginn's own iterate_forward
    freqs = model.freqs_cis[:, : x.shape[1]]
    ref_h, *_ = model.iterate_forward(e, h0.clone(), freqs, block_idx0.clone(), None,
                                      num_steps=args.T)  # int: a 0-d tensor breaks len() in iterate_forward
    h = h0.clone()
    for t in range(args.T):
        h = step(h, t)
    out["check_vs_iterate_forward_maxabs"] = (model.transformer.ln_f(h).float() - ref_h.float()).abs().max().item()
    print("check vs iterate_forward", out["check_vs_iterate_forward_maxabs"], flush=True)

    # 1. sync sweep
    traj = {}
    h = h0.clone()
    maxT = 4 * args.T
    for t in range(1, maxT + 1):
        h = step(h, t - 1)
        if t in (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128):
            traj[t] = h.clone()
    ref_nll, ref_pred = score(traj[args.T])
    out["sync"] = {}
    for t, s in traj.items():
        nll, pred = score(s)
        disp = rel(step(s, t), s)
        out["sync"][t] = dict(ppl=math.exp(nll), agree_ref=(pred == ref_pred).float().mean().item(),
                              step_rel=disp)
        print("sync", t, out["sync"][t], flush=True)

    # 2. Lipschitz near T_ref state
    s = traj[args.T]
    g = torch.Generator(device="cuda").manual_seed(1)
    noise = (torch.randn(s.shape, device="cuda", generator=g) * 0.01 * s.float().std()).to(s.dtype)
    out["lipschitz"] = ((step(s + noise, args.T).float() - step(s, args.T).float()).norm()
                        / noise.float().norm()).item()
    print("lipschitz", out["lipschitz"], flush=True)

    # 3. async schedules
    B, L = x.shape
    out["async"] = []
    for seed in range(args.seeds):
        g = torch.Generator(device="cuda").manual_seed(100 + seed)
        scheds = []
        for p, mult in ((0.5, 1), (0.5, 2), (0.25, 1), (0.25, 2)):
            R = int(round(args.T * mult / p))
            scheds.append((f"bern_p{p}_x{mult}", torch.rand(R, B, L, device="cuda", generator=g) < p))
        for R in (int(1.5 * args.T), 2 * args.T):
            keys = torch.rand(B, L, R, device="cuda", generator=g)
            m = torch.zeros(B, L, R, dtype=torch.bool, device="cuda")
            m.scatter_(-1, keys.argsort(-1)[..., : args.T], True)
            scheds.append((f"exact{args.T}_over{R}", m.permute(2, 0, 1)))
        for name, masks in scheds:
            h = h0.clone()
            for r, m in enumerate(masks):
                h = torch.where(m.unsqueeze(-1), step(h, r), h)
            nll, pred = score(h)
            row = dict(schedule=name, seed=seed, ppl=math.exp(nll),
                       agree_ref=(pred == ref_pred).float().mean().item())
            out["async"].append(row)
            print("async", row, flush=True)

    # 4. path independence
    torch.manual_seed(1)
    h1 = model.initialize_state(e)
    h = h1.clone()
    for t in range(args.T):
        h = step(h, t)
    nll, pred = score(h)
    out["path"] = dict(ppl=math.exp(nll), agree_ref=(pred == ref_pred).float().mean().item(),
                       state_rel=rel(h, traj[args.T]))
    out["ref"] = dict(ppl=math.exp(ref_nll))
    print("path", out["path"], "ref", out["ref"], flush=True)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(out, indent=2) + "\n")
    print("saved", args.output)


if __name__ == "__main__":
    main()
