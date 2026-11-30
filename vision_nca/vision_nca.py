#!/usr/bin/env python3
"""MFM-style vision: self-classifying CIFAR-10 with local-attention cellular automata.

A 32x32 image is cut into 2x2 patches -> a 16x16 grid of cells. Each cell holds a
state vector and is updated by a shared rule that looks only at its 3x3
neighbourhood (local attention + MLP, gated residual). Every cell outputs class
logits; the image prediction is the mean over cells (the "observer").

2x2 design over the attention range and the update schedule:
  local_sync    3x3 neighbourhood, all cells update every step
  local_async   3x3 neighbourhood, each cell updates with p=0.5 per step (trained)
  global_sync   all-to-all attention over cells (ViT-like looped block)
  global_async  all-to-all, async training

Evaluation (all variants, same schedules):
  - steps T at and far beyond training (persistence / stability, T up to 256)
  - async update rates p in {1, 0.75, 0.5, 0.25, 0.1}
  - damage: fraction of cells permanently dead (state 0, never update),
    accuracy read from live cells only; and mid-run damage + recovery
  - state noise injection
  - per-cell agreement with the majority (how consensus-like the grid is)
"""
from __future__ import annotations

import argparse
import io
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
    "local_sync": dict(local=True, p_train=1.0),
    "local_async": dict(local=True, p_train=0.5),
    "global_sync": dict(local=False, p_train=1.0),
    "global_async": dict(local=False, p_train=0.5),
    # small world: 3x3 neighbourhood + k fixed random long-range links per cell
    "sw2_async": dict(local=True, p_train=0.5, k_long=2),
    "sw4_async": dict(local=True, p_train=0.5, k_long=4),
    "sw8_async": dict(local=True, p_train=0.5, k_long=8),
}


# ----------------------------------------------------------------------------- data
def load_cifar(cache: Path):
    cache.mkdir(parents=True, exist_ok=True)
    f = cache / "cifar10.npz"
    if not f.exists():
        from datasets import load_dataset
        ds = load_dataset("uoft-cs/cifar10")
        out = {}
        for split in ("train", "test"):
            imgs = np.stack([np.asarray(im.convert("RGB"), dtype=np.uint8) for im in ds[split]["img"]])
            out[f"x_{split}"] = imgs
            out[f"y_{split}"] = np.asarray(ds[split]["label"], dtype=np.int64)
        np.savez(f, **out)
    d = np.load(f)
    return {k: d[k] for k in d.files}


MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)


def to_tensor(x_uint8, dev):
    x = torch.from_numpy(x_uint8).to(dev).permute(0, 3, 1, 2).float() / 255.0
    return (x - MEAN.to(dev)) / STD.to(dev)


def augment(x):
    B = x.shape[0]
    flip = torch.rand(B, device=x.device) < 0.5
    x = torch.where(flip.view(B, 1, 1, 1), x.flip(3), x)
    xp = F.pad(x, (4, 4, 4, 4), mode="reflect")
    i, j = torch.randint(0, 9, (2,))
    return xp[:, :, i:i + 32, j:j + 32]


# ----------------------------------------------------------------------------- model
class CellRule(nn.Module):
    """One shared update rule. local=True: each cell attends to its 3x3 neighbourhood."""

    def __init__(self, d=128, heads=4, local=True, grid=16, k_long=0, link_seed=1234):
        super().__init__()
        self.d, self.h, self.local, self.grid, self.k_long = d, heads, local, grid, k_long
        self.n1 = nn.LayerNorm(d)
        self.n2 = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.o = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.gate = nn.Linear(d, d)
        # learned bias per neighbour slot: 9 local (3x3) + k_long random long-range links
        self.rel = nn.Parameter(torch.zeros(heads, 9 + k_long))
        if k_long:
            # fixed random wiring, chosen once (like physical long wires); never a 3x3 neighbour
            g = torch.Generator().manual_seed(link_seed)
            N = grid * grid
            links = torch.empty(N, k_long, dtype=torch.long)
            for i in range(N):
                r, c = divmod(i, grid)
                near = {(rr * grid + cc) for rr in range(r - 1, r + 2) for cc in range(c - 1, c + 2)
                        if 0 <= rr < grid and 0 <= cc < grid}
                cand = torch.tensor([j for j in range(N) if j not in near])
                links[i] = cand[torch.randperm(len(cand), generator=g)[:k_long]]
            self.register_buffer("links", links, persistent=True)

    def forward(self, s, alive=None):
        # s: [B, G, G, d]
        B, G, _, D = s.shape
        x = self.n1(s)
        q = self.q(x).view(B, G * G, self.h, D // self.h).transpose(1, 2)  # B h N hd
        k, v = self.kv(x).chunk(2, -1)
        if self.local:
            # gather 3x3 neighbours with zero padding (dead/border cells contribute zeros)
            def nb(t):
                t = t.permute(0, 3, 1, 2)  # B D G G
                t = F.unfold(t, 3, padding=1)  # B D*9 N
                return t.view(B, self.h, D // self.h, 9, G * G).permute(0, 1, 4, 3, 2)  # B h N 9 hd
            kn, vn = nb(k), nb(v)
            valid = torch.ones(B, 1, G, G, device=s.device) if alive is None else alive.float().unsqueeze(1)
            vm = F.unfold(valid, 3, padding=1).view(B, 1, 9, G * G).permute(0, 1, 3, 2)  # B 1 N 9
            if self.k_long:
                def far(t):  # B G G D -> B h N k hd
                    t = t.reshape(B, G * G, self.h, D // self.h)[:, self.links]  # B N k h hd
                    return t.permute(0, 3, 1, 2, 4)
                kn = torch.cat([kn, far(k)], 3)
                vn = torch.cat([vn, far(v)], 3)
                vfar = valid.view(B, G * G)[:, self.links].unsqueeze(1)  # B 1 N k
                vm = torch.cat([vm, vfar], 3)
            att = (q.unsqueeze(3) * kn).sum(-1) / math.sqrt(D // self.h) + self.rel.view(1, self.h, 1, -1)
            att = att.masked_fill(vm < 0.5, float("-inf"))
            att = att.softmax(-1).nan_to_num(0.0)
            a = (att.unsqueeze(-1) * vn).sum(3)  # B h N hd
        else:
            k = k.view(B, G * G, self.h, D // self.h).transpose(1, 2)
            v = v.view(B, G * G, self.h, D // self.h).transpose(1, 2)
            mask = None
            if alive is not None:
                mask = alive.view(B, 1, 1, G * G)
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        a = a.transpose(1, 2).reshape(B, G, G, D)
        upd = self.o(a)
        upd = upd + self.mlp(self.n2(s + upd))
        g = torch.sigmoid(self.gate(x))
        return g * upd


class CellGrid(nn.Module):
    def __init__(self, d=128, heads=4, local=True, n_cls=10, k_long=0):
        super().__init__()
        self.d = d
        self.embed = nn.Conv2d(3, d, 2, stride=2)  # each cell sees its own 2x2 patch
        self.pos = nn.Parameter(torch.zeros(1, 16, 16, d))
        nn.init.normal_(self.pos, std=0.02)
        self.rule = CellRule(d, heads, local, k_long=k_long)
        self.readout = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, n_cls))
        self.local = local

    def init_state(self, img):
        e = self.embed(img).permute(0, 2, 3, 1)  # B 16 16 d
        return e + self.pos, e

    def run(self, img, steps, p=1.0, dead=None, noise=0.0, gen=None, damage_at=None, damage_mask=None,
            keep_traj=False):
        s, _ = self.init_state(img)
        alive = None if dead is None else ~dead
        if alive is not None:
            s = s * alive.unsqueeze(-1)
        traj = []
        for t in range(steps):
            if damage_at is not None and t == damage_at:
                s = s.masked_fill(damage_mask.unsqueeze(-1), 0.0)  # wipe, cells stay alive
            ds = self.rule(s, alive)
            if p < 1.0:
                m = torch.rand(s.shape[:3], device=s.device, generator=gen) < p
            else:
                m = torch.ones(s.shape[:3], dtype=torch.bool, device=s.device)
            if alive is not None:
                m = m & alive
            s = s + ds * m.unsqueeze(-1)
            if noise > 0:
                s = s + noise * torch.randn(s.shape, device=s.device, generator=gen)
            if keep_traj:
                traj.append(s)
        return s, traj

    def logits(self, s):
        return self.readout(s)  # B G G C


def cell_loss(model, s, y, alive=None):
    lg = model.logits(s)
    B, G, _, C = lg.shape
    ce = F.cross_entropy(lg.view(-1, C), y.repeat_interleave(G * G), reduction="none").view(B, G, G)
    if alive is not None:
        return (ce * alive).sum() / alive.sum()
    return ce.mean()


def predict(model, s, alive=None):
    lg = model.logits(s).float()
    pr = lg.softmax(-1)
    if alive is not None:
        pr = pr * alive.unsqueeze(-1)
    vote = pr.sum((1, 2)).argmax(-1)
    cell_pred = lg.argmax(-1)
    agree = (cell_pred == vote.view(-1, 1, 1)).float()
    if alive is not None:
        agree = (agree * alive).sum((1, 2)) / alive.sum((1, 2))
    else:
        agree = agree.mean((1, 2))
    return vote, agree.mean().item()


# ----------------------------------------------------------------------------- train / eval
def train(args, data):
    cfg = VARIANTS[args.variant]
    torch.manual_seed(args.seed)
    dev = "cuda"
    model = CellGrid(args.d, args.heads, cfg["local"], k_long=cfg.get("k_long", 0)).to(dev)
    nparam = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    xtr, ytr = data["x_train"], data["y_train"]
    rng = np.random.default_rng(args.seed)
    log = []
    t0 = time.time()
    for step in range(1, args.steps + 1):
        lr = args.lr * min(1.0, step / 500) * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        for g in opt.param_groups:
            g["lr"] = lr
        idx = rng.integers(0, len(xtr), args.batch)
        x = augment(to_tensor(xtr[idx], dev))
        y = torch.from_numpy(ytr[idx]).to(dev)
        T = int(rng.integers(args.t_min, args.t_max + 1))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            s, _ = model.run(x, T, p=cfg["p_train"])
            loss = cell_loss(model, s, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % args.log_every == 0 or step == 1:
            row = dict(step=step, loss=loss.item(), lr=lr, minutes=(time.time() - t0) / 60)
            log.append(row)
            print(json.dumps(row), flush=True)
    return model, log, nparam


@torch.no_grad()
def evaluate(model, data, args):
    model.eval()
    dev = "cuda"
    n = args.eval_n
    x = to_tensor(data["x_test"][:n], dev)
    y = torch.from_numpy(data["y_test"][:n]).to(dev)
    T0 = args.t_max
    res = {}

    def acc_of(**kw):
        accs, agrees = [], []
        for i in range(0, n, 250):
            xb, yb = x[i:i + 250], y[i:i + 250]
            kw2 = dict(kw)
            dead = kw2.pop("dead_frac", None)
            dmask = None
            if dead:
                g = torch.Generator(device=dev).manual_seed(123 + i)
                dmask = torch.rand(xb.shape[0], 16, 16, device=dev, generator=g) < dead
                kw2["dead"] = dmask
            wipe = kw2.pop("wipe_frac", None)
            if wipe:
                g = torch.Generator(device=dev).manual_seed(321 + i)
                # wipe a contiguous square region (like knocking out a block of tiles)
                wm = torch.zeros(xb.shape[0], 16, 16, dtype=torch.bool, device=dev)
                side = int(round(16 * math.sqrt(wipe)))
                wm[:, :side, :side] = True
                kw2["damage_mask"] = wm
            g = torch.Generator(device=dev).manual_seed(7 + i)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                s, _ = model.run(xb, gen=g, **kw2)
            vote, agree = predict(model, s, None if dmask is None else ~dmask)
            accs.append((vote == yb).float().mean().item())
            agrees.append(agree)
        return float(np.mean(accs)), float(np.mean(agrees))

    res["steps"] = {}
    for T in (1, 4, 8, T0 // 2, T0, 2 * T0, 4 * T0, 8 * T0):
        a, ag = acc_of(steps=T)
        res["steps"][T] = dict(acc=a, agree=ag)
        print("steps", T, a, ag, flush=True)
    res["async"] = {}
    for p in (1.0, 0.75, 0.5, 0.25, 0.1):
        T = int(round(T0 / p))
        a, ag = acc_of(steps=T, p=p)
        res["async"][p] = dict(steps=T, acc=a, agree=ag)
        print("async", p, a, ag, flush=True)
    res["dead_cells"] = {}
    for f in (0.1, 0.3, 0.5):
        a, ag = acc_of(steps=T0, dead_frac=f)
        res["dead_cells"][f] = dict(acc=a, agree=ag)
        print("dead", f, a, ag, flush=True)
    res["wipe_recover"] = {}
    for f in (0.25, 0.5):
        a, ag = acc_of(steps=2 * T0, damage_at=T0, wipe_frac=f)
        res["wipe_recover"][f] = dict(acc=a, agree=ag, note="square region wiped at step T0, run to 2*T0")
        print("wipe", f, a, ag, flush=True)
    res["noise"] = {}
    for sd in (0.05, 0.2):
        a, ag = acc_of(steps=T0, noise=sd)
        res["noise"][sd] = dict(acc=a, agree=ag)
        print("noise", sd, a, ag, flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=list(VARIANTS), required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--t-min", type=int, default=16)
    ap.add_argument("--t-max", type=int, default=32)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--eval-n", type=int, default=10000)
    ap.add_argument("--cache", default=os.path.expanduser("~/.cache/vision_nca"))
    ap.add_argument("--out", default="vision_nca/results")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.steps, args.log_every, args.eval_n = 30, 10, 1000
    data = load_cifar(Path(args.cache))
    model, log, nparam = train(args, data)
    res = evaluate(model, data, args)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = args.variant + ("_smoke" if args.smoke else "")
    (out / f"{tag}.json").write_text(json.dumps(dict(args=vars(args), params=nparam, train_log=log, eval=res),
                                                indent=2) + "\n")
    if not args.smoke:
        torch.save(model.state_dict(), out / f"{tag}.pt")


if __name__ == "__main__":
    main()
