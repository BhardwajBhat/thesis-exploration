#!/usr/bin/env python3
"""DiffLogic CA kill test: can a logic-gate cellular automaton classify MNIST?

Every pixel of a 28x28 MNIST image is a cell. All cells run the same circuit of
two-input logic gates (DiffLogic: Petersen et al. NeurIPS'22; DiffLogic CA: Miotti
et al. arXiv:2506.04912). Each cell has S state bits; at each step it reads its 3x3
neighbourhood (9*S bits) plus its own binarized pixel bit, a perception circuit
reduces that to P bits, and an update circuit maps [own state, perception, pixel]
to the new S state bits. The last 10*k state bits are the class readout: the score
for class c is the popcount of its k bits. The image prediction is the vote of the
live cells (sum of popcounts, argmax), as in self-classifying MNIST (Randazzo et al.,
Distill 2020).

Gates: each gate has 16 logits over the 16 boolean functions of (a, b); every
function is c0 + c1*a + c2*b + c3*a*b, so the relaxation is the softmax-weighted
mix of those coefficients. Wiring is fixed and random. Init is residual (90% on
"pass a"), and the update circuit carries a state lane: gate j of every update
layer is wired to state bit j, so at init the state mostly persists.

Modes: soft (relaxed gates, real-valued state), ste (forward uses the argmax gate,
gradient through the soft mix), hard (crystallized circuit: binary everywhere, what
an FPGA would run). Hard accuracy is the number that matters.

Usage:
  python difflogic_ca/difflogic_ca.py --smoke --out /tmp/dlca_smoke
  python difflogic_ca/difflogic_ca.py --tag sync --p-train 1.0 --out difflogic_ca/results
  python difflogic_ca/difflogic_ca.py --tag async --p-train 0.5 --out difflogic_ca/results
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

# 16 two-input boolean functions as coefficients over the basis [1, a, b, a*b]
FUNCS = ["false", "and", "a_and_not_b", "a", "not_a_and_b", "b", "xor", "or",
         "nor", "xnor", "not_b", "a_or_not_b", "not_a", "not_a_or_b", "nand", "true"]
COEF = torch.tensor([
    [0, 0, 0, 0], [0, 0, 0, 1], [0, 1, 0, -1], [0, 1, 0, 0],
    [0, 0, 1, -1], [0, 0, 1, 0], [0, 1, 1, -2], [0, 1, 1, -1],
    [1, -1, -1, 1], [1, -1, -1, 2], [1, 0, -1, 0], [1, 0, -1, 1],
    [1, -1, 0, 0], [1, -1, 0, 1], [1, 0, 0, -1], [1, 0, 0, 0]], dtype=torch.float32)
TRUTH = {  # reference truth tables for tests: f(a, b)
    0: lambda a, b: 0, 1: lambda a, b: a & b, 2: lambda a, b: a & (1 - b), 3: lambda a, b: a,
    4: lambda a, b: (1 - a) & b, 5: lambda a, b: b, 6: lambda a, b: a ^ b, 7: lambda a, b: a | b,
    8: lambda a, b: 1 - (a | b), 9: lambda a, b: 1 - (a ^ b), 10: lambda a, b: 1 - b,
    11: lambda a, b: a | (1 - b), 12: lambda a, b: 1 - a, 13: lambda a, b: (1 - a) | b,
    14: lambda a, b: 1 - (a & b), 15: lambda a, b: 1}
PASS_A = 3
TRIVIAL = {0, 3, 5, 10, 12, 15}          # constants, wires, inverters: no LUT logic needed
USES_A = [f for f in range(16) if f not in (0, 5, 10, 15)]
USES_B = [f for f in range(16) if f not in (0, 3, 12, 15)]


class LogicLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, gen: torch.Generator, lane: int = 0,
                 pass_prob: float = 0.9, init_std: float = 0.0):
        super().__init__()
        cover = torch.randperm(in_dim, generator=gen).repeat(math.ceil(out_dim / in_dim))[:out_dim]
        a = cover.clone()
        if lane:
            a[:lane] = torch.arange(lane)   # gate j reads input j (state lane)
        b = torch.randint(0, in_dim, (out_dim,), generator=gen)
        same = b == a
        b[same] = (b[same] + 1 + torch.randint(0, in_dim - 1, (int(same.sum()),), generator=gen)) % in_dim
        self.in_dim, self.out_dim = in_dim, out_dim
        self.register_buffer("idx_a", a)
        self.register_buffer("idx_b", b)
        w = torch.randn(out_dim, 16, generator=gen) * init_std   # all-zero logits = constant 0.5 gate (dead)
        if pass_prob > 1 / 16:
            w[:, PASS_A] += math.log(pass_prob * 15 / (1 - pass_prob))
        self.w = nn.Parameter(w)
        self.register_buffer("table", COEF.clone())

    def coeffs(self, mode: str) -> torch.Tensor:
        hard = self.table[self.w.argmax(-1)]
        if mode == "hard":
            return hard
        soft = F.softmax(self.w, -1) @ self.table
        if mode == "soft":
            return soft
        return hard + soft - soft.detach()          # ste

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        a = torch.index_select(x, -1, self.idx_a)     # ~5x faster than fancy indexing (fwd+bwd)
        b = torch.index_select(x, -1, self.idx_b)
        return c[..., 0] + c[..., 1] * a + c[..., 2] * b + c[..., 3] * a * b


class LogicCA(nn.Module):
    def __init__(self, S=64, k=4, pix_bits=1, perc=(1024, 1024, 512), upd=(512, 256), seed=0,
                 perc_pass=0.9, upd_pass=0.9, init_state="zero", init_std=1.0, nb_pix=False):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.S, self.k, self.pix_bits, self.init_state, self.nb_pix = S, k, pix_bits, init_state, nb_pix
        px = 9 * pix_bits if nb_pix else pix_bits      # inject the 3x3 pixel neighbourhood every step
        assert 10 * k <= S and all(w >= S for w in upd)
        dims = [9 * S + px, *perc]
        self.perc = nn.ModuleList(LogicLayer(dims[i], dims[i + 1], gen, pass_prob=perc_pass, init_std=init_std) for i in range(len(perc)))
        P = perc[-1]
        udims = [S + P + px, *upd, S]
        self.upd = nn.ModuleList(LogicLayer(udims[i], udims[i + 1], gen, lane=S, pass_prob=upd_pass, init_std=init_std) for i in range(len(udims) - 1))

    def layers(self):
        return list(self.perc) + list(self.upd)

    def coeffs(self, mode):
        return [l.coeffs(mode) for l in self.layers()]

    def n_gates(self):
        return sum(l.out_dim for l in self.layers())

    def step(self, s, pix, cs):
        B, H, W, S = s.shape
        sp = F.pad(s, (0, 0, 1, 1, 1, 1))            # zero border
        nb = torch.cat([sp[:, i:i + H, j:j + W] for i in range(3) for j in range(3)], -1)
        if self.nb_pix:
            pp = F.pad(pix, (0, 0, 1, 1, 1, 1))
            pix = torch.cat([pp[:, i:i + H, j:j + W] for i in range(3) for j in range(3)], -1)
        x = torch.cat([nb, pix], -1).view(B, H * W, -1)
        npc = len(self.perc)
        for layer, c in zip(self.perc, cs[:npc]):
            x = layer(x, c)
        u = torch.cat([s.view(B, H * W, S), x, pix.view(B, H * W, -1)], -1)
        for layer, c in zip(self.upd, cs[npc:]):
            u = layer(u, c)
        return u.view(B, H, W, S)

    def run(self, pix, T, mode="soft", p=1.0, alive=None, ste_state=False, gen=None,
            damage_at=None, damage_mask=None, cs=None, ckpt=False):
        B, H, W, _ = pix.shape
        s = pix.new_zeros(B, H, W, self.S)
        if self.init_state == "pixel":                 # every state bit starts as the pixel bit
            s = pix[..., :1].expand(B, H, W, self.S).clone()
        cs = self.coeffs(mode) if cs is None else cs
        for t in range(T):
            if damage_at is not None and t == damage_at:
                s = s.masked_fill(damage_mask.unsqueeze(-1), 0.0)
            if ckpt and torch.is_grad_enabled():
                new = checkpoint(self.step, s, pix, cs, use_reentrant=False)
            else:
                new = self.step(s, pix, cs)
            if ste_state and mode != "hard":
                new = new + (new.round() - new).detach()
            m = None
            if p < 1.0:
                m = torch.rand(s.shape[:3], device=s.device, generator=gen) < p
            if alive is not None:
                m = alive if m is None else (m & alive)
            if m is None:
                s = new
            else:
                m = m.unsqueeze(-1).to(s.dtype)
                s = m * new + (1 - m) * s
        return s

    def popcounts(self, s):
        r = s[..., self.S - 10 * self.k:]
        return r.reshape(*s.shape[:-1], 10, self.k).sum(-1)      # B H W 10

    # ------------------------------------------------------------------ liveness / gate count
    @torch.no_grad()
    def active_gates(self):
        """Gates whose output can reach the readout through the circuit, iterated over time."""
        S, R = self.S, 10 * self.k
        funcs = [l.w.argmax(-1).cpu() for l in self.layers()]
        npc = len(self.perc)
        live_state = torch.zeros(S, dtype=torch.bool)
        live_state[S - R:] = True
        while True:
            live_out = live_state.clone()
            live = [None] * len(self.layers())
            # backward through update layers
            for i in range(len(self.layers()) - 1, npc - 1, -1):
                l, f = self.layers()[i], funcs[i]
                live[i] = live_out
                need = torch.zeros(l.in_dim, dtype=torch.bool)
                ua = live_out & torch.isin(f, torch.tensor(USES_A))
                ub = live_out & torch.isin(f, torch.tensor(USES_B))
                need[l.idx_a.cpu()[ua]] = True
                need[l.idx_b.cpu()[ub]] = True
                live_out = need
            upd_in = live_out                               # [S + P + pix]
            new_state = live_state | upd_in[:S]
            live_out = upd_in[S:S + self.perc[-1].out_dim]
            for i in range(npc - 1, -1, -1):
                l, f = self.layers()[i], funcs[i]
                live[i] = live_out
                need = torch.zeros(l.in_dim, dtype=torch.bool)
                ua = live_out & torch.isin(f, torch.tensor(USES_A))
                ub = live_out & torch.isin(f, torch.tensor(USES_B))
                need[l.idx_a.cpu()[ua]] = True
                need[l.idx_b.cpu()[ub]] = True
                live_out = need
            nb_bits = live_out[:9 * S].view(9, S).any(0)
            new_state = new_state | nb_bits
            if torch.equal(new_state, live_state):
                break
            live_state = new_state
        per_layer = []
        for i, l in enumerate(self.layers()):
            f = funcs[i]
            nontriv = ~torch.isin(f, torch.tensor(sorted(TRIVIAL)))
            per_layer.append(dict(gates=l.out_dim, live=int(live[i].sum()), live_logic=int((live[i] & nontriv).sum())))
        hist = torch.bincount(torch.cat(funcs), minlength=16).tolist()
        return dict(total=self.n_gates(), live=sum(d["live"] for d in per_layer),
                    live_logic=sum(d["live_logic"] for d in per_layer), live_state_bits=int(live_state.sum()),
                    per_layer=per_layer, func_hist=dict(zip(FUNCS, hist)))


# ----------------------------------------------------------------------------- data
def load_mnist(cache=Path.home() / ".cache" / "difflogic_mnist.npz"):
    if not cache.exists():
        from datasets import load_dataset
        ds = load_dataset("ylecun/mnist")
        arr = {}
        for split in ("train", "test"):
            arr[f"x_{split}"] = np.stack([np.array(im) for im in ds[split]["image"]]).astype(np.uint8)
            arr[f"y_{split}"] = np.array(ds[split]["label"], dtype=np.int64)
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, **arr)
    d = np.load(cache)
    return {k: d[k] for k in d.files}


def pix_bits(x_uint8: np.ndarray, nbits: int, dev) -> torch.Tensor:
    x = torch.from_numpy(x_uint8).to(dev).float()
    th = [128] if nbits == 1 else [64, 128, 192][:nbits]
    return torch.stack([(x >= t).float() for t in th], -1)          # B 28 28 nbits


def cell_loss(model, s, y, scale, alive=None):
    lg = model.popcounts(s) * scale
    B, H, W, C = lg.shape
    ce = F.cross_entropy(lg.reshape(-1, C), y.repeat_interleave(H * W), reduction="none").view(B, H, W)
    if alive is not None:
        return (ce * alive).sum() / alive.sum()
    return ce.mean()


def predict(model, s, alive=None):
    pc = model.popcounts(s)                                    # B H W 10
    if alive is not None:
        pc = pc * alive.unsqueeze(-1)
    vote = pc.sum((1, 2)).argmax(-1)
    cell = pc.argmax(-1)
    agree = (cell == vote.view(-1, 1, 1)).float()
    agree = (agree * alive).sum((1, 2)) / alive.sum((1, 2)) if alive is not None else agree.mean((1, 2))
    return vote, agree


# ----------------------------------------------------------------------------- train / eval
def train(args, data, dev):
    torch.manual_seed(args.seed)
    model = LogicCA(args.S, args.k, args.pix_bits, tuple(args.perc), tuple(args.upd), args.seed,
                    args.perc_pass, args.upd_pass, args.init_state, args.init_std, args.nb_pix).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    rng = np.random.default_rng(args.seed)
    xtr, ytr = data["x_train"], data["y_train"]
    log, t0 = [], time.time()
    for step in range(1, args.steps + 1):
        lr = args.lr * min(1.0, step / 200) * (0.5 * (1 + math.cos(math.pi * step / args.steps)) * 0.9 + 0.1)
        for g in opt.param_groups:
            g["lr"] = lr
        idx = rng.integers(0, len(xtr), args.batch)
        pix = pix_bits(xtr[idx], args.pix_bits, dev)
        y = torch.from_numpy(ytr[idx]).to(dev)
        T = int(rng.integers(args.t_min, args.t_max + 1))
        alive = pix[..., 0] > 0.5                       # living cells = digit pixels, as in self-classifying MNIST
        s = model.run(pix, T, mode=args.gates, p=args.p_train, alive=alive, ste_state=args.ste_state, ckpt=args.ckpt)
        loss = cell_loss(model, s, y, args.scale, alive.float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = [l.w.grad.norm().item() for l in model.layers()] if (step % args.log_every == 0 or step == 1) else None
        opt.step()
        if step % args.log_every == 0 or step == 1:
            with torch.no_grad():
                vote, agree = predict(model, s, alive.float())
                row = dict(step=step, loss=loss.item(), train_acc=(vote == y).float().mean().item(),
                           agree=agree.mean().item(), lr=lr, minutes=(time.time() - t0) / 60,
                           img_per_s=step * args.batch / (time.time() - t0),
                           mem_gb=torch.cuda.max_memory_allocated() / 1e9,
                           grad_norms=[float(f"{g:.2e}") for g in gn],
                           not_pass=[round((l.w.argmax(-1) != PASS_A).float().mean().item(), 3) for l in model.layers()])
                if step % (args.log_every * 10) == 0 or step == 1:
                    row["hard_acc_1k"] = quick_acc(model, data, args, dev, "hard", 1000)
                    row["soft_acc_1k"] = quick_acc(model, data, args, dev, "soft", 1000)
            log.append(row)
            print(json.dumps(row), flush=True)
    return model, log


@torch.no_grad()
def quick_acc(model, data, args, dev, mode, n):
    T = args.t_max
    accs = []
    for i in range(0, n, args.eval_batch):
        pix = pix_bits(data["x_test"][i:i + args.eval_batch][: n - i], args.pix_bits, dev)
        y = torch.from_numpy(data["y_test"][i:i + args.eval_batch][: n - i]).to(dev)
        alive = pix[..., 0] > 0.5
        s = model.run(pix, T, mode=mode, alive=alive, ste_state=args.ste_state)
        accs.append((predict(model, s, alive.float())[0] == y).float().sum().item())
    return sum(accs) / n


@torch.no_grad()
def evaluate(model, data, args, dev):
    model.eval()
    n, T0, G = args.eval_n, args.t_max, 28
    x_all, y_all = data["x_test"][:n], torch.from_numpy(data["y_test"][:n]).to(dev)
    res = {}

    def acc_of(mode="hard", T=T0, p=1.0, dead=0.0, wipe=0.0, corrupt=0.0, seed=0):
        correct, agrees = 0, []
        for i in range(0, n, args.eval_batch):
            pix = pix_bits(x_all[i:i + args.eval_batch], args.pix_bits, dev)
            y = y_all[i:i + args.eval_batch]
            B = pix.shape[0]
            g = torch.Generator(device=dev).manual_seed(1000 * seed + i)
            alive = pix[..., 0] > 0.5                   # digit cells; "dead" kills a fraction of them
            if dead:
                alive = alive & (torch.rand(B, G, G, device=dev, generator=g) >= dead)
            kw = {}
            if wipe:
                side = int(round(G * math.sqrt(wipe)))
                wm = torch.zeros(B, G, G, dtype=torch.bool, device=dev)
                wm[:, :side, :side] = True
                kw = dict(damage_at=T0, damage_mask=wm)
            cs = None
            if corrupt:
                cs = []
                for layer in model.layers():
                    f = layer.w.argmax(-1).unsqueeze(0).expand(G * G, -1).clone()   # per-cell circuits
                    flip = torch.rand(f.shape, device=dev, generator=g) < corrupt
                    f[flip] = torch.randint(0, 16, (int(flip.sum()),), device=dev, generator=g)
                    cs.append(layer.table[f])                                        # N out 4
            s = model.run(pix, T, mode=mode, p=p, alive=alive, ste_state=args.ste_state, gen=g, cs=cs, **kw)
            vote, agree = predict(model, s, alive.float())
            correct += (vote == y).sum().item()
            agrees.append(agree.mean().item())
        return correct / n, float(np.mean(agrees))

    res["soft"] = dict(zip(("acc", "agree"), acc_of("soft")))
    res["hard"] = dict(zip(("acc", "agree"), acc_of("hard")))
    print("soft", res["soft"], "hard", res["hard"], flush=True)
    res["hard_steps"] = {}
    for T in (T0 // 2, T0, 2 * T0, 4 * T0):
        res["hard_steps"][T] = dict(zip(("acc", "agree"), acc_of(T=T)))
        print("steps", T, res["hard_steps"][T], flush=True)
    res["hard_async"] = {}
    for p in (0.75, 0.5, 0.25):
        T = int(round(T0 / p))
        res["hard_async"][p] = dict(steps=T, **dict(zip(("acc", "agree"), acc_of(T=T, p=p))))
        print("async", p, res["hard_async"][p], flush=True)
    res["hard_dead"] = {}
    for f in (0.1, 0.3, 0.5):
        res["hard_dead"][f] = dict(zip(("acc", "agree"), acc_of(dead=f)))
        print("dead", f, res["hard_dead"][f], flush=True)
    res["hard_wipe"] = {}
    for f in (0.25, 0.5):
        res["hard_wipe"][f] = dict(zip(("acc", "agree"), acc_of(T=2 * T0, wipe=f)),
                                   note="top-left square state wiped at step T0, run to 2*T0")
        print("wipe", f, res["hard_wipe"][f], flush=True)
    res["hard_gate_corruption"] = {}
    for f in (0.001, 0.01, 0.05):
        res["hard_gate_corruption"][f] = dict(zip(("acc", "agree"), acc_of(corrupt=f)),
                                              note="per cell, this fraction of gates set to a random function")
        print("corrupt", f, res["hard_gate_corruption"][f], flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="sync")
    ap.add_argument("--p-train", type=float, default=1.0)
    ap.add_argument("--S", type=int, default=64)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--pix-bits", type=int, default=1)
    ap.add_argument("--perc", type=int, nargs="+", default=[1024, 1024, 512])
    ap.add_argument("--upd", type=int, nargs="+", default=[512, 256])
    ap.add_argument("--gates", choices=["soft", "ste"], default="soft")
    ap.add_argument("--perc-pass", type=float, default=0.9, help="init prob of pass-a in perception gates")
    ap.add_argument("--upd-pass", type=float, default=0.9, help="init prob of pass-a in update gates")
    ap.add_argument("--init-state", choices=["zero", "pixel"], default="zero")
    ap.add_argument("--nb-pix", action="store_true", help="inject the 3x3 pixel neighbourhood every step")
    ap.add_argument("--init-std", type=float, default=1.0, help="std of random gate logits (difflogic default 1)")
    ap.add_argument("--ste-state", action="store_true")
    ap.add_argument("--scale", type=float, default=2.0, help="logit = popcount * scale")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--t-min", type=int, default=20)
    ap.add_argument("--t-max", type=int, default=28)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--ckpt", action="store_true", help="gradient checkpointing per CA step")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-n", type=int, default=10000)
    ap.add_argument("--eval-batch", type=int, default=250)
    ap.add_argument("--out", default="difflogic_ca/results")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.steps, args.log_every, args.eval_n = 30, 10, 500
    dev = "cuda"
    data = load_mnist()
    t0 = time.time()
    model, log = train(args, data, dev)
    train_min = (time.time() - t0) / 60
    gates = model.active_gates()
    print("gates", {k: v for k, v in gates.items() if k != "per_layer"}, flush=True)
    res = evaluate(model, data, args, dev)
    lc = gates["live_logic"]
    lut = {"cells": 784, "logic_gates_per_cell": lc, "total_logic_gates": 784 * lc,
           "luts_at_6_gates_per_lut": math.ceil(784 * lc / 6), "luts_at_4_gates_per_lut": math.ceil(784 * lc / 4),
           "kv260_luts": 117120}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{args.tag}.json").write_text(json.dumps(dict(
        args=vars(args), gates=gates, lut_estimate=lut, train_minutes=train_min,
        eval=res, train_log=log), indent=1))
    torch.save(model.state_dict(), out / f"{args.tag}.pt")
    print("saved", out / f"{args.tag}.json", flush=True)


if __name__ == "__main__":
    main()
