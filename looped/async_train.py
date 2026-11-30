#!/usr/bin/env python3
"""Can a looped LM be trained to run asynchronously?

Small looped transformer LM (prelude -> looped core -> coda, Huginn-style input
injection), trained on WikiText-103 in a 2x2 design:

  A  plain        synchronous loops, fixed T
  B  fp           synchronous + terminal fixed-point loss (cf. arXiv:2608.18222)
  C  async        random per-position update masks during training (cf. ViTCA)
  D  async_fp     both

Every variant is then evaluated under the same schedules:
  - synchronous T = 1..32 (does extra depth help, hold, or hurt?)
  - asynchronous Bernoulli(p) masks and exact-k random-timing schedules
  - path independence (random vs zero initial state)
  - damage: a fraction of positions never update; PPL on the healthy positions
  - fixed-point diagnostics: per-step displacement, local Lipschitz ratio

The loop operator is h' = F(h; e) = norm(core(adapter([norm(h), e]))), with e the
prelude output, so a fixed point h* = F(h*; e) is well defined.

Usage:
  python looped/async_train.py --variant plain --out looped/results/async_train
  python looped/async_train.py --variant async_fp --steps 50 --smoke  # quick check
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VARIANTS = {
    "plain": dict(fp=False, async_train=False),
    "fp": dict(fp=True, async_train=False),
    "async": dict(fp=False, async_train=True),
    "async_fp": dict(fp=True, async_train=True),
}


# ----------------------------------------------------------------------------- data
def load_tokens(cache_dir: Path):
    """GPT-2-tokenised WikiText-103 (raw) train/validation/test as uint16 arrays."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    need = [s for s in ("train", "validation", "test") if not (cache_dir / f"{s}.npy").exists()]
    if need:
        from datasets import load_dataset
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("gpt2")
        ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")
        for split in need:
            texts = [t for t in ds[split]["text"] if t.strip()]
            ids = []
            for i in range(0, len(texts), 10000):
                for row in tok(texts[i:i + 10000], add_special_tokens=False)["input_ids"]:
                    ids.extend(row)
                    ids.append(tok.eos_token_id)
            arr = np.asarray(ids, dtype=np.uint16)
            np.save(cache_dir / f"{split}.npy", arr)
            print(f"tokenised {split}: {arr.size:,} tokens", flush=True)
    for split in ("train", "validation", "test"):
        out[split] = np.load(cache_dir / f"{split}.npy", mmap_mode="r")
    return out


def batch_iter(arr, batch, seqlen, seed):
    rng = np.random.default_rng(seed)
    n = arr.shape[0] - seqlen - 1
    while True:
        idx = rng.integers(0, n, batch)
        x = np.stack([arr[i:i + seqlen + 1] for i in idx]).astype(np.int64)
        yield torch.from_numpy(x)


# ----------------------------------------------------------------------------- model
class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x) * self.w


def rope_cache(seqlen, hd, device, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, hd, 2, device=device).float() / hd))
    t = torch.arange(seqlen, device=device).float()
    f = torch.outer(t, inv)
    return f.cos(), f.sin()


def apply_rope(x, cos, sin):  # x [B,H,L,hd]
    x1, x2 = x[..., ::2], x[..., 1::2]
    c, s = cos[None, None, : x.shape[2]], sin[None, None, : x.shape[2]]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), -1).flatten(-2)


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        hidden = int(8 * d / 3 // 64 * 64)
        self.w12 = nn.Linear(d, 2 * hidden, bias=False)
        self.w3 = nn.Linear(hidden, d, bias=False)

    def forward(self, x, cos, sin):
        B, L, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).reshape(B, L, D))
        g, u = self.w12(self.n2(x)).chunk(2, -1)
        return x + self.w3(F.silu(g) * u)


class LoopLM(nn.Module):
    def __init__(self, vocab=50257, d=512, heads=8, n_pre=1, n_core=2, n_coda=1, maxlen=1024):
        super().__init__()
        self.d = d
        self.emb = nn.Embedding(vocab, d)
        self.pre = nn.ModuleList(Block(d, heads) for _ in range(n_pre))
        self.core = nn.ModuleList(Block(d, heads) for _ in range(n_core))
        self.coda = nn.ModuleList(Block(d, heads) for _ in range(n_coda))
        self.n_e, self.n_h, self.n_state, self.n_out = RMSNorm(d), RMSNorm(d), RMSNorm(d), RMSNorm(d)
        self.adapter = nn.Linear(2 * d, d, bias=False)
        cos, sin = rope_cache(maxlen, d // heads, "cpu")
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def encode(self, ids):
        x = self.emb(ids)
        for b in self.pre:
            x = b(x, self.cos, self.sin)
        return self.n_e(x)

    def step(self, h, e):
        x = self.adapter(torch.cat([self.n_h(h), e], -1))
        for b in self.core:
            x = b(x, self.cos, self.sin)
        return self.n_state(x)

    def decode(self, h):
        x = h
        for b in self.coda:
            x = b(x, self.cos, self.sin)
        return F.linear(self.n_out(x), self.emb.weight)


# ----------------------------------------------------------------------------- loop drivers
def run_sync(model, e, T, h0=None):
    h = torch.zeros_like(e) if h0 is None else h0
    for _ in range(T):
        h = model.step(h, e)
    return h


def run_masked(model, e, masks, h0=None):
    """masks: [R, B, L] bool. Each round, positions with True take F(h); others keep h."""
    h = torch.zeros_like(e) if h0 is None else h0
    for m in masks:
        h = torch.where(m.unsqueeze(-1), model.step(h, e), h)
    return h


def bernoulli_masks(R, B, L, p, device, gen=None):
    return torch.rand(R, B, L, device=device, generator=gen) < p


def exactk_masks(R, k, B, L, device, gen=None):
    keys = torch.rand(B, L, R, device=device, generator=gen)
    chosen = keys.argsort(-1)[..., :k]
    m = torch.zeros(B, L, R, dtype=torch.bool, device=device)
    m.scatter_(-1, chosen, True)
    return m.permute(2, 0, 1)


# ----------------------------------------------------------------------------- train
def train(args):
    cfg = VARIANTS[args.variant]
    torch.manual_seed(args.seed)
    dev = "cuda"
    data = load_tokens(Path(args.data_cache))
    model = LoopLM(d=args.d, heads=args.heads, n_core=args.n_core).to(dev)
    nparam = sum(p.numel() for p in model.parameters())
    print(f"variant={args.variant} params={nparam/1e6:.1f}M cfg={cfg}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95),
                            weight_decay=0.1, fused=True)
    it = batch_iter(data["train"], args.batch, args.seqlen, args.seed)
    B, L = args.batch, args.seqlen
    rounds = int(round(args.T / args.p_train))
    log = []
    t0 = time.time()
    model.train()
    for step in range(1, args.steps + 1):
        lr = args.lr * min(1.0, step / args.warmup) * \
            (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, step / args.steps))))
        for g in opt.param_groups:
            g["lr"] = lr
        xy = next(it).to(dev, non_blocking=True)
        x, y = xy[:, :-1], xy[:, 1:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            e = model.encode(x)
            if cfg["async_train"]:
                h = run_masked(model, e, bernoulli_masks(rounds, B, L, args.p_train, dev))
            else:
                h = run_sync(model, e, args.T)
            logits = model.decode(h)
            ce = F.cross_entropy(logits.float().flatten(0, 1), y.flatten())
            loss = ce
            fp = torch.zeros((), device=dev)
            if cfg["fp"]:
                # terminal fixed-point objective: one more step must not move the state
                h_next = model.step(h, e)
                fp = (h_next.float() - h.float()).pow(2).mean()
                loss = ce + args.fp_weight * fp
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % args.log_every == 0 or step == 1:
            tok_s = step * B * L / (time.time() - t0)
            row = dict(step=step, ce=ce.item(), fp=fp.item(), lr=lr, gnorm=gn.item(),
                       tok_per_s=tok_s, minutes=(time.time() - t0) / 60)
            log.append(row)
            print(json.dumps(row), flush=True)
        if not math.isfinite(loss.item()):
            raise RuntimeError("non-finite loss")
    return model, data, log, nparam


# ----------------------------------------------------------------------------- eval
@torch.no_grad()
def evaluate(model, data, args):
    model.eval()
    dev = "cuda"
    arr = data["test"]
    L = args.seqlen
    nwin = args.eval_windows
    starts = np.linspace(0, arr.shape[0] - L - 2, nwin).astype(np.int64)
    xy = torch.from_numpy(np.stack([arr[s:s + L + 1] for s in starts]).astype(np.int64)).to(dev)
    x, y = xy[:, :-1], xy[:, 1:]
    B = x.shape[0]
    res = {}

    def score(h, keep=None):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model.decode(h).float()
        nll = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="none").view(B, L)
        if keep is not None:
            nll = nll[keep]
        return nll.mean().item(), logits.argmax(-1)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        e = model.encode(x)

    def sync(T, h0=None):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return run_sync(model, e, T, h0)

    def masked(m, h0=None):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return run_masked(model, e, m, h0)

    # synchronous depth sweep
    ref_h = sync(args.T)
    ref_nll, ref_pred = score(ref_h)
    res["sync"] = {}
    states = {}
    for T in (1, 2, 4, 6, 8, 12, 16, 24, 32, 64):
        h = sync(T)
        states[T] = h
        nll, pred = score(h)
        nxt = model.step(h.to(torch.bfloat16), e).float() if False else None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            disp = (model.step(h, e).float() - h.float()).pow(2).mean().sqrt().item()
        res["sync"][T] = dict(ppl=math.exp(nll), agree_ref=(pred == ref_pred).float().mean().item(),
                              step_rms=disp)
    # local Lipschitz ratio around the trained-depth state
    gen = torch.Generator(device=dev).manual_seed(0)
    hT = ref_h.float()
    noise = torch.randn(hT.shape, device=dev, generator=gen) * 0.01
    with torch.autocast("cuda", dtype=torch.bfloat16):
        fa, fb = model.step(hT, e).float(), model.step(hT + noise, e).float()
    res["lipschitz"] = ((fa - fb).norm() / noise.norm()).item()

    # asynchronous schedules
    res["async"] = []
    for seed in range(args.eval_seeds):
        g = torch.Generator(device=dev).manual_seed(100 + seed)
        sched = []
        for p, mult in ((0.5, 1), (0.5, 2), (0.25, 1), (0.25, 2)):
            R = int(round(args.T * mult / p))
            sched.append((f"bern_p{p}_x{mult}", bernoulli_masks(R, B, L, p, dev, g)))
        for R in (int(1.5 * args.T), 2 * args.T, 3 * args.T):
            sched.append((f"exact{args.T}_over{R}", exactk_masks(R, args.T, B, L, dev, g)))
        for name, m in sched:
            nll, pred = score(masked(m))
            res["async"].append(dict(schedule=name, seed=seed, ppl=math.exp(nll),
                                     agree_ref=(pred == ref_pred).float().mean().item()))

    # path independence: random initial state
    g = torch.Generator(device=dev).manual_seed(7)
    h0 = torch.randn(e.shape, device=dev, generator=g).to(e.dtype)
    res["path"] = {}
    for T in (args.T, 4 * args.T):
        nll, pred = score(sync(T, h0))
        res["path"][T] = dict(ppl=math.exp(nll), agree_ref=(pred == ref_pred).float().mean().item(),
                              state_rel_to_zero_init=((sync(T, h0).float() - states.get(T, sync(T)).float()).norm()
                                                      / states.get(T, sync(T)).float().norm()).item())

    # damage: fraction f of positions never update (stay at h0 = 0)
    res["damage"] = {}
    for f in (0.1, 0.3):
        g = torch.Generator(device=dev).manual_seed(11)
        dead = torch.rand(B, L, device=dev, generator=g) < f
        m = (~dead).unsqueeze(0).expand(args.T, B, L)
        healthy = ~dead
        nll, _ = score(masked(m), keep=healthy)
        base_nll, _ = score(ref_h, keep=healthy)
        res["damage"][f] = dict(ppl_healthy=math.exp(nll), ppl_healthy_undamaged=math.exp(base_nll))
    res["ref"] = dict(T=args.T, ppl=math.exp(ref_nll))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=list(VARIANTS), required=True)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seqlen", type=int, default=512)
    ap.add_argument("--T", type=int, default=8)
    ap.add_argument("--p-train", type=float, default=0.5)
    ap.add_argument("--fp-weight", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--n-core", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--eval-windows", type=int, default=128)
    ap.add_argument("--eval-seeds", type=int, default=2)
    ap.add_argument("--data-cache", default=os.path.expanduser("~/.cache/looplm_wt103"))
    ap.add_argument("--out", default="looped/results/async_train")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.eval_windows, args.eval_seeds, args.log_every = 8, 1, 10

    model, data, log, nparam = train(args)
    res = evaluate(model, data, args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = args.variant + ("_smoke" if args.smoke else "")
    (out / f"{tag}.json").write_text(json.dumps(
        dict(args=vars(args), params=nparam, train_log=log, eval=res), indent=2) + "\n")
    if not args.smoke:
        torch.save(model.state_dict(), out / f"{tag}.pt")
    print(json.dumps(res["sync"], indent=1))
    print("async", json.dumps(res["async"][: 7], indent=1))
    print("path", res["path"], "damage", res["damage"], "lip", res["lipschitz"])


if __name__ == "__main__":
    main()
