#!/usr/bin/env python3
"""Re-evaluate trained looped LMs under dead positions, with dead cells hidden.

In async_train.py's damage test, dead positions never update (state stays 0)
but live positions still attend to them and read garbage. Here we also remove
dead positions from attention keys, i.e. a live cell simply cannot see a dead
neighbour (as a fabric would if a tile stops responding). Self-attention is
always allowed, so no query row is fully masked.

Modes per dead fraction f:
  visible     original test: dead cells stay in attention
  hide_core   dead keys masked inside the looped core only
  hide_all    dead keys masked in the core and the coda (decoder)

Usage:
  python looped/damage_mask_eval.py --ckpt-dir looped/results/async_train \
      --variants plain fp async async_fp
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import async_train as AT

_KEY_MASK = {"core": None, "coda": None}


def _patched_forward(self, x, cos, sin, _where=None):
    B, L, D = x.shape
    q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
    q, k = AT.apply_rope(q, cos, sin), AT.apply_rope(k, cos, sin)
    km = _KEY_MASK.get(getattr(self, "_where", None))
    if km is None:
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    else:
        causal = torch.ones(L, L, dtype=torch.bool, device=x.device).tril()
        eye = torch.eye(L, dtype=torch.bool, device=x.device)
        m = causal.unsqueeze(0) & (km.unsqueeze(1) | eye.unsqueeze(0))  # B, Lq, Lk
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=m.unsqueeze(1))
    x = x + self.o(a.transpose(1, 2).reshape(B, L, D))
    g, u = self.w12(self.n2(x)).chunk(2, -1)
    return x + self.w3(F.silu(g) * u)


AT.Block.forward = _patched_forward


@torch.no_grad()
def run(model, data, args, variant):
    dev = "cuda"
    for b in model.core:
        b._where = "core"
    for b in model.coda:
        b._where = "coda"
    for b in model.pre:
        b._where = "pre"
    arr = data["test"]
    L = args.seqlen
    starts = np.linspace(0, arr.shape[0] - L - 2, args.eval_windows).astype(np.int64)
    xy = torch.from_numpy(np.stack([arr[s:s + L + 1] for s in starts]).astype(np.int64)).to(dev)
    x, y = xy[:, :-1], xy[:, 1:]
    B = x.shape[0]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        e = model.encode(x)

    def nll_on(h, keep):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model.decode(h).float()
        nll = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").view(B, L)
        return nll[keep].mean().item()

    out = {}
    for f in args.fracs:
        g = torch.Generator(device=dev).manual_seed(11)
        dead = torch.rand(B, L, device=dev, generator=g) < f
        alive = ~dead
        masks = alive.unsqueeze(0).expand(args.T, B, L)
        row = {}
        _KEY_MASK["core"] = _KEY_MASK["coda"] = None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h_ref = AT.run_sync(model, e, args.T)
        row["undamaged"] = math.exp(nll_on(h_ref, alive))
        for mode in ("visible", "hide_core", "hide_all"):
            _KEY_MASK["core"] = alive if mode in ("hide_core", "hide_all") else None
            _KEY_MASK["coda"] = None
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = AT.run_masked(model, e, masks)
            _KEY_MASK["coda"] = alive if mode == "hide_all" else None
            row[mode] = math.exp(nll_on(h, alive))
            _KEY_MASK["core"] = _KEY_MASK["coda"] = None
        out[f] = row
        print(variant, f, json.dumps({k: round(v, 3) for k, v in row.items()}), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", default="looped/results/async_train")
    ap.add_argument("--variants", nargs="+", default=["plain", "fp", "async", "async_fp"])
    ap.add_argument("--fracs", nargs="+", type=float, default=[0.1, 0.3, 0.5])
    ap.add_argument("--T", type=int, default=8)
    ap.add_argument("--seqlen", type=int, default=512)
    ap.add_argument("--eval-windows", type=int, default=128)
    ap.add_argument("--data-cache", default=os.path.expanduser("~/.cache/looplm_wt103"))
    ap.add_argument("--out", default="looped/results/async_train/damage_mask.json")
    args = ap.parse_args()
    data = AT.load_tokens(Path(args.data_cache))
    results = {}
    for v in args.variants:
        ck = Path(args.ckpt_dir) / f"{v}.pt"
        if not ck.exists():
            print("missing", ck)
            continue
        model = AT.LoopLM().cuda()
        model.load_state_dict(torch.load(ck, map_location="cuda"))
        model.eval()
        results[v] = run(model, data, args, v)
        del model
        torch.cuda.empty_cache()
    Path(args.out).write_text(json.dumps(results, indent=2) + "\n")
    print("saved", args.out)


if __name__ == "__main__":
    main()
