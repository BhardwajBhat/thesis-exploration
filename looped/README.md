# Looped-language-model kill test

Tests whether adaptive recurrent depth has enough headroom to justify a hardware thesis.
The model is `ByteDance/Ouro-1.4B` (four recurrent passes); results are from GPU 0,
an RTX 4090.

## Run

The released Ouro remote code works with Transformers 4.55 but not the repository's
5.20 installation. A temporary compatible environment was used:

```bash
uv venv --python 3.10 /tmp/venv-ouro
uv pip install --python /tmp/venv-ouro/bin/python transformers==4.55.0
uv pip install --python /tmp/venv-ouro/bin/python torch==2.6.0 \
  --index-url https://download.pytorch.org/whl/cu124
CUDA_VISIBLE_DEVICES=0 /tmp/venv-ouro/bin/python looped/kill_test.py
```

The script evaluates 3,072 WikiText-2 next-token positions. It obtains all four
intermediate recurrent outputs, evaluates the released exit gate, calibrates a
simple logit-margin exit policy on half the tokens, and tests it on the other half.
It also measures fixed-depth forward latency after warmup.

## Result

See `results/ouro_kill.json`.

| Depth | NLL | Top-1 agreement with depth 4 | Relative latency |
|---:|---:|---:|---:|
| 1 | 6.036 | 49.8% | 1.00x |
| 2 | 4.452 | 68.8% | 1.99x |
| 3 | 3.736 | 86.1% | 2.97x |
| 4 | 3.591 | 100% | 3.96x |

There is real oracle headroom: the first depth agreeing with depth 4 is depth
1/2/3/4 for 49.8/22.1/16.8/11.3% of tokens. An oracle therefore uses about
1.91 steps on average instead of four.

The available gates do not realize this headroom:

- The released learned gate's most likely depth is 4 for 90.4% of tokens.
- Its exact match with the agreement oracle is only 12.2%.
- A calibrated logit-margin policy uses 3.236 steps on held-out tokens (80.9% of
  full recurrent compute) while retaining 99.0% top-1 agreement with depth 4.
- This is only a ~1.24x ideal compute reduction, before controller, compaction,
  and intermediate LM-head costs. Computing a full-vocabulary margin at every
  depth is itself unsuitable for edge hardware.

## Verdict

**Do not pursue generic adaptive-depth serving.** CDB already covers GPU
scheduling, while the cheap implementable policy leaves modest headroom.

A narrower hardware thesis survives only conditionally: train a tiny hidden-state
exit gate that approaches the ~1.91-step oracle without intermediate vocabulary
projections, then combine it with on-chip recurrent weights or hardware slack.
Kill that direction unless the cheap gate reaches <=2.6 mean steps at >=99%
depth-4 agreement (at least ~1.5x ideal recurrent-compute reduction) on reasoning
benchmarks, not just WikiText.

## Asynchronous-relaxation test (`async_relax.py`)

Question: is one Ouro loop a convergent "bounce" (a contraction with a fixed
point), and can loops run asynchronously, with each position updating at random
times from stale neighbours (chaotic relaxation), and still match synchronous
loops? 16 WikiText-2 windows x 256 tokens (4,096 predictions), RTX 4090. The
hand-written loop reproduces Ouro's own forward pass exactly (max abs diff 0.0).
Results: `results/async_relax.json`.

Synchronous loops past the trained depth (PPL):

| T | 1 | 2 | 3 | **4 (trained)** | 5 | 8 | 12 |
|---|---:|---:|---:|---:|---:|---:|---:|
| PPL | 154.1 | 28.7 | 14.95 | **13.64** | 14.36 | 14.76 | 17.60 |
| top-1 = T4 | 53% | 72% | 89% | 100% | 89% | 87% | 79% |

The state does not settle: relative step size stays at 0.11-0.26 after T=4, and
the local Lipschitz ratio near the T=4 state is 1.27-1.75 (expansive, not
contractive). Ouro's loop is a trained 4-step unroll, not a fixed-point solver.

Asynchronous schedules (mean of 3 seeds, synchronous T=4 = PPL 13.64):

| schedule | PPL | Δ | top-1 = sync T4 |
|---|---:|---:|---:|
| exactly 4 updates per position, spread over 6 rounds | 15.39 | +12.8% | 84.6% |
| exactly 4 updates, over 8 rounds | 15.92 | +16.7% | 82.0% |
| exactly 4 updates, over 12 rounds | 17.41 | +27.6% | 78.3% |
| Bernoulli p=0.5, ~4 updates | 22.67 | +66% | 72.1% |
| Bernoulli p=0.5, ~8 updates | 19.56 | +43% | 74.8% |
| Bernoulli p=0.25, ~4 updates | 30.88 | +126% | 65.1% |
| Bernoulli p=0.25, ~8 updates | 23.09 | +69% | 69.7% |

Verdict: an off-the-shelf looped LM cannot be run asynchronously. Even the mildest
schedule (same 4 updates per position, only the timing randomised) costs 13% PPL.
The chaotic-relaxation argument needs a contractive operator and Ouro is not one.
This does not rule out a model *trained* to be contractive (DEQ-style, or trained
under random update schedules); that needs a training run.

## Async-trained looped LM (`async_train.py`, 2026-11-30)

38.7M-parameter looped LM (1 prelude, 2-layer looped core with input
re-injection, 1 coda), WikiText-103, 12k steps, T=8, single seed each.
Results: `results/async_train/`.

| | plain | fixed-point loss | async-trained (p=0.5) | async + fixed-point |
|---|---:|---:|---:|---:|
| PPL at T=8 | 30.005 | 29.959 | 30.014 | 30.164 |
| PPL at T=1 / 2 / 4 | 84.3 / 42.1 / 31.7 | 82.7 / 41.5 / 31.2 | 56.9 / 35.8 / 30.6 | 54.8 / 35.5 / 30.7 |
| state step at T=64 | .0079 | .0046 | .0051 | .0043 |
| async p=0.25, 32 rounds | 30.36 | 30.24 | 30.11 | 30.26 |
| random-init state diff, T=32 | .020 | .013 | .009 | .009 |
| frozen cells 10% / 30% (PPL on live) | 33.7 / 43.4 | 33.6 / 43.2 | 32.2 / 37.9 | 32.2 / 37.7 |
| dead cells hidden 10% / 30% | 38.0 / 63.1 | 37.8 / 62.7 | 37.9 / 63.3 | 38.1 / 63.2 |
| local Lipschitz | .562 | .551 | .549 | .531 |

Findings:
- Unlike Ouro, every variant here is contractive and tolerates asynchronous
  schedules almost for free. Likely cause: input re-injection each loop
  (h <- F(h, e)) anchors the fixed point; Ouro uses h <- F(h).
- Async training buys anytime behaviour (T=1 PPL 57 vs 84) and better use of
  frozen/stale neighbours, at no final-quality cost; 1.65x slower training.
- The fixed-point loss tightens settling but adds little on top of async.
- No variant tolerates truly missing tokens (dead cells hidden from attention):
  all lose ~26% PPL at 10% and ~2x at 30%. A token's identity is unique
  information; a fabric for language needs reliable token storage (or replication)
  with best-effort compute only.

## Huginn-3.5B async test (`huginn_async.py`, A100, 2026-11-30)

Huginn's own step functions (exact match with `iterate_forward`, max diff 0.0),
8 x 256 WikiText-2 tokens, reference T=32 (PPL 14.54). Results:
`results/huginn_async.json`.

| T | 1 | 4 | 8 | 16 | 24 | **32** | 64 | 128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PPL | 105.8 | 22.6 | 16.0 | 14.55 | 14.52 | **14.54** | 14.54 | 14.53 |
| step size | .886 | .473 | .210 | .050 | .015 | .0071 | .0028 | .0025 |

Local Lipschitz 0.66 (contractive). Every async schedule stays within +-0.1 PPL
of synchronous (p=0.5 or 0.25 per round, or exactly 32 updates at random times;
top-1 agreement 0.98-0.99). A different random initial state gives PPL 14.53,
agreement 0.996.

**Verdict:** asynchronous relaxation works on a real 3.5B recurrent-depth LM with
no retraining. Ouro failed because its loop replaces the state (h <- F(h)); Huginn
and our small models re-inject the input each loop (h <- F(h, e)) and are
contractive. This qualifies the "non-settling" label in arXiv:2608.18222: the
state keeps a small residual motion (~0.25%/step), but outputs are stable.
