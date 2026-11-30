# DiffLogic CA for MNIST self-classification: kill test (2026-11-30, yellowstone A100 GPUs 2/3)

Question: can a cellular automaton made of two-input logic gates (DiffLogic CA, Miotti et al. arXiv:2506.04912;
gates from Petersen et al. NeurIPS'22) classify MNIST at about 95% with a few thousand gates per cell? If yes, it
maps onto FPGA LUTs as a fault-tolerant spatial vision fabric.

**Verdict: killed.** After one tuning round (about 15 configurations, 300 to 6,000 steps), the best crystallized
(hard) circuit reaches **11.6%** test accuracy and the best relaxed (soft) model **27.1%**. The kill line was about 95% hard.

## Setup (`difflogic_ca.py`, tests `test_difflogic_ca.py`)

- 28 × 28 grid, one cell per pixel, binarized image (threshold 128). Each cell has S = 64 state bits. Each step the
  cell reads its 3×3 neighbourhood state (9·64 bits) plus pixel bit(s). A perception circuit of logic layers feeds an
  update circuit that writes the 64 new state bits. All cells share one circuit.
- Gates: softmax over the 16 two-input boolean functions (each written as c0 + c1·a + c2·b + c3·ab), fixed random
  wiring. The update circuit has a state lane (gate j of every update layer reads state bit j). Init is random logits
  (std 1) plus an optional pass-through-a bias.
- Readout: the last 40 state bits form 10 classes × 4 bits; class score = popcount. Cells live on digit pixels only
  (as in Randazzo et al., Distill 2020); loss = per-cell CE on popcount × scale; prediction = vote of live cells.
- Modes: soft (relaxed), STE (forward uses argmax gates, gradient through soft), hard (crystallized, 0/1 everywhere).
- Unit tests (9 pass): relaxations exact on {0,1} and in [0,1]; the hard circuit equals a bitwise truth-table
  reference; soft equals hard when gates are saturated; wiring in range; state lane passes state at pass-through init;
  dead cells never update; random-logit init is not constant.
- `index_select` gather instead of fancy indexing: about 5× faster per layer (fwd+bwd).

## Results

| run | T | circuit (gates/cell) | training | soft acc | hard acc | live logic gates | train time |
|---|---|---|---|---|---|---:|---:|
| long_t8 | 8-12 | perc 1024, upd 512-256-64 (1856) | soft, upd pass 0.9 | 19.8% | 11.6% | 12 | 10.6 min |
| long_t20 | 16-24 | same | soft, upd pass 0.99 | **27.1%** | 8.5% | 0 | 21.4 min |
| nbpix_t4 | 4-8 | perc 2048, upd 1024-512-64 (3648), 3×3 pixels injected every step | soft | 24.7% | **11.6%** | 26 | 11.8 min |
| nbpix_t4_ste | 4-8 | same | STE | 10.7% | 8.7% | 85 | 11.8 min |

6,000 steps, batch 32, Adam lr 0.01, cosine schedule. Accuracy on the full 10k MNIST test set. Chance is 10%; the
predict-always-"1" baseline is 11.35%, so 11.6% hard is essentially a constant prediction. Full eval JSONs (async
rates, dead cells, wipe, gate corruption) are in `results/`; they are meaningless at chance accuracy.
Short 300-500-step checks (T = 1, 4, 8; 1 or 3 perception layers; lr 0.01/0.03; pass-through 0, 0.9, 0.99, 0.999;
zero vs pixel initial state; all cells vs digit cells) all stayed at loss 2.27-2.30 (chance 2.303).

## Diagnosis

1. **The layer code is fine.** A plain feed-forward logic-gate network (4 × 8,000 gates, 784 binarized pixels) using
   the same `LogicLayer` reaches **93.3% hard / 93.4% soft** in 3,000 steps (12 s). So the problem is the CA, not the gates.
2. **Gradient reached every layer once gates started with random logits.** All-zero logits made every gate a constant
   0.5 (zero input gradient); that was fixed and is tested. Per-layer gradient norms were 1e-3 to 1e-1 at T = 1 to 20.
3. **But the soft model barely learns, and what it learns does not crystallize.** Training loss fell only from 2.30
   to 2.19-2.20 in 6,000 steps. Soft accuracy reached 20-27%, but the argmax circuit kept almost every gate at
   pass-through (85-96% of perception gates, but 0-26 live logic gates per cell), so hard accuracy stayed at chance.
   Training in STE mode (to optimise the hard circuit directly) made the loss rise (2.3 → 3.0-3.8) and did not learn.
4. **Likely cause:** a cell sees only its 3×3 neighbourhood, so the class must be computed by a deep, recurrent
   logic circuit with a global vote. Soft gates in a recurrent loop drift toward 0.5-valued states, and the gradient
   signal per gate is far weaker than in a feed-forward LGN. Published DiffLogic CA results are pattern generation
   (Game of Life, checkerboard, lizard) with dense per-step supervision, not classification.

## What was not tried (one tuning round only)

Larger scale and much longer training (the feed-forward LGN needed 32k gates; ours had 1.8-3.6k per cell), gate
temperature annealing, per-step deep supervision of the readout bits, curriculum in T, and pooling/multi-scale cells.
Each is plausible but none addresses the core gap: 27% soft vs a 95% hard target.

## FPGA mapping (not reached)

The plan was to estimate KV260 LUTs only if hard accuracy passed. For scale: 784 cells × 3,648 gates ≈ 2.86M two-input
gates ≈ 480k-720k 6-LUTs, about 4-6× the KV260's 117k LUTs, so even a passing model would need time-multiplexing or
far fewer gates per cell.
