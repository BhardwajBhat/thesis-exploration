"""Unit tests: python -m pytest -q difflogic_ca/test_difflogic_ca.py (CPU is fine)."""
import itertools
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import difflogic_ca as dl  # noqa: E402


def test_relaxations_exact_on_binary():
    for f in range(16):
        for a, b in itertools.product((0, 1), repeat=2):
            c = dl.COEF[f]
            val = c[0] + c[1] * a + c[2] * b + c[3] * a * b
            assert val.item() == dl.TRUTH[f](a, b), (dl.FUNCS[f], a, b)


def test_relaxation_in_unit_interval():
    a = torch.rand(1000)
    b = torch.rand(1000)
    for f in range(16):
        c = dl.COEF[f]
        v = c[0] + c[1] * a + c[2] * b + c[3] * a * b
        assert v.min() >= -1e-6 and v.max() <= 1 + 1e-6


def _model(init_std=0.0):
    return dl.LogicCA(S=48, k=4, pix_bits=1, perc=(256, 128), upd=(96, 64), seed=3, init_std=init_std)


def test_wiring_in_range_and_lane():
    m = _model()
    for l in m.layers():
        assert l.idx_a.min() >= 0 and l.idx_a.max() < l.in_dim
        assert l.idx_b.min() >= 0 and l.idx_b.max() < l.in_dim
        assert (l.idx_a != l.idx_b).all()
    for l in m.upd:
        assert torch.equal(l.idx_a[: m.S], torch.arange(m.S))


def test_hard_equals_soft_when_saturated():
    torch.manual_seed(0)
    m = _model()
    with torch.no_grad():
        for l in m.layers():
            f = torch.randint(0, 16, (l.out_dim,))
            l.w.zero_()
            l.w[torch.arange(l.out_dim), f] = 60.0      # softmax is one-hot to fp32 precision
    pix = (torch.rand(2, 28, 28, 1) > 0.5).float()
    s_hard = m.run(pix, 6, mode="hard")
    s_soft = m.run(pix, 6, mode="soft")
    assert torch.equal(s_hard, s_soft.round())
    assert (s_soft - s_hard).abs().max() < 1e-4
    assert set(s_hard.unique().tolist()) <= {0.0, 1.0}


def test_hard_circuit_matches_bitwise_reference():
    torch.manual_seed(1)
    m = _model()
    with torch.no_grad():
        for l in m.layers():
            l.w.normal_()
    pix = (torch.rand(1, 28, 28, 1) > 0.5).float()
    s0 = (torch.rand(1, 28, 28, m.S) > 0.5).float()
    out = m.step(s0, pix, m.coeffs("hard"))
    # reference: evaluate cell (5, 7) with python ints and truth tables
    sp = torch.nn.functional.pad(s0, (0, 0, 1, 1, 1, 1))
    nb = torch.cat([sp[:, 5 + i, 7 + j] for i in range(3) for j in range(3)], -1)[0]
    x = [int(v) for v in torch.cat([nb, pix[0, 5, 7]]).tolist()]
    for l in m.perc:
        f = l.w.argmax(-1).tolist()
        x = [dl.TRUTH[f[g]](x[l.idx_a[g]], x[l.idx_b[g]]) for g in range(l.out_dim)]
    u = [int(v) for v in s0[0, 5, 7].tolist()] + x + [int(pix[0, 5, 7, 0])]
    for l in m.upd:
        f = l.w.argmax(-1).tolist()
        u = [dl.TRUTH[f[g]](u[l.idx_a[g]], u[l.idx_b[g]]) for g in range(l.out_dim)]
    assert out[0, 5, 7].int().tolist() == u


def test_residual_init_keeps_state():
    m = _model()
    pix = torch.zeros(1, 28, 28, 1)
    s0 = (torch.rand(1, 28, 28, m.S) > 0.5).float()
    out = m.step(s0, pix, m.coeffs("hard"))     # all gates = pass a, lane j -> state j
    assert torch.equal(out, s0)


def test_async_mask_and_dead_cells():
    m = _model()
    pix = (torch.rand(2, 28, 28, 1) > 0.5).float()
    alive = torch.ones(2, 28, 28, dtype=torch.bool)
    alive[:, :5] = False
    s = m.run(pix, 4, mode="hard", p=0.5, alive=alive, gen=torch.Generator().manual_seed(0))
    assert (s[:, :5] == 0).all()                 # dead cells never update from zero


def test_active_gates_runs():
    m = _model()
    g = m.active_gates()
    assert 0 < g["live"] <= g["total"]


def test_random_init_not_constant():
    l = dl.LogicLayer(8, 32, torch.Generator().manual_seed(0), pass_prob=0.0, init_std=1.0)
    x = torch.rand(4, 8, requires_grad=True)
    l(x, l.coeffs("soft")).sum().backward()
    assert x.grad.abs().sum() > 0          # all-zero logits would give constant 0.5 and zero input gradient
