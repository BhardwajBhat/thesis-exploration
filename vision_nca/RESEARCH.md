# MFM-style computing for vision: literature check (2026-11-30)

Question: language does not fit an asynchronous, local, best-effort fabric
(see `looped/ASYNC_RELAX_RESEARCH.md`). Does vision fit better?

## Why vision is a better match on paper

- **Locality is native.** An image is already a 2D grid; neighbouring pixels are
  correlated, and many decisions (segmentation, denoising, texture, early
  features) are local. Language needs global attention over a 1D causal stream.
- **No causal ordering.** Vision cells can update in any order; language decode is
  inherently sequential.
- **Natural redundancy.** Many cells see the same object, so losing some cells is
  like occlusion, which vision models already must tolerate.

## Evidence that it works (all from neural cellular automata, NCA)

- **Self-classifying MNIST** (Randazzo et al., Distill 2020). Each pixel cell sees
  only its 3x3 neighbourhood; cells reach a consensus on which digit they form and
  re-converge when the digit is changed. Asynchronous updates in training.
- **ViTCA** (NeurIPS 2022). Localized self-attention as the cell rule, trained
  with a 50% random update rate; adapts to other update rates at test time, stays
  stable over thousands of updates, resists damage. A U-Net CA baseline diverged.
- **Reasoning NCAs** (arXiv:2609.36126, Sep 2026). Strictly local, asynchronous
  cells solve mazes, Sudoku and ARC-AGI-1, recover from damage; stochasticity
  helps at test time.
- **DiffLogic CA** (Google, arXiv:2506.04912, 2025). NCA whose rule is a learned
  *logic-gate circuit* (as few as 5 gates for a checkerboard, 465-577 for richer
  patterns). Works with 60% asynchronous updates; asynchronously trained circuits
  recover better from a damaged 10x10 region. Explicitly cites Ackley's robust
  computing and argues the circuits map to FPGAs/ASICs at nanosecond inference.
- **Reviews:** "A New Kind of Network?" (TMLR, arXiv:2604.24990, includes NCA
  self-classification on MNIST and CIFAR-10 with a reference implementation);
  "Applications of NCA" (arXiv:2609.24595, Sep 2026) notes deployment on
  Raspberry Pi, phones and ESP32 microcontrollers, and that NCA classification
  still trails standard architectures.
- Medical: NCA classifiers for white blood cells and microscopy claim robustness
  and explainability with small models (arXiv:2404.05584, 2508.12324).

## The weak spot

Accuracy. NCA classification works on MNIST and narrow domains; on CIFAR-10 and
beyond it trails CNNs/ViTs. The open question is how much of the gap is due to
strict locality versus training recipes, and what robustness you buy for it.

## Hardware angle (relevant to the FPGA/architecture thesis)

- An NCA is the clearest match to MFM: identical cells, local communication, no
  global clock needed if trained asynchronously.
- DiffLogic CA makes each cell a tiny logic circuit, which an FPGA implements
  directly: one small circuit per cell (or per tile of cells), neighbours wired
  locally, free-running without a global schedule.
- We found no paper that builds an asynchronous, tile-based FPGA fabric for a
  *learned* NCA vision task and measures accuracy, throughput, energy and fault
  tolerance together. Classical CA hardware (CAM-8, FPGA CA engines, a RISC-V CA
  co-processor) exists but runs hand-written rules.

## Our experiment (`vision_nca.py`)

CIFAR-10, 16x16 grid of cells (2x2 patches), 0.25M-parameter shared rule, every
cell predicts the class, image prediction = vote of cells. 2x2 design:

| | synchronous training | asynchronous training (p=0.5) |
|---|---|---|
| local 3x3 attention | local_sync | local_async |
| global attention | global_sync | global_async |

Evaluated under: steps far beyond training (stability), test-time update rates
p in {1, .75, .5, .25, .1}, permanently dead cells (10-50%), a wiped square
region with recovery, and state noise. Results in `vision_nca/results/`.

## Results (CIFAR-10, single seed each, 0.25M-param shared rule)

Async-trained (p=0.5) variants; accuracy %:

| condition | local 3x3 | +2 links | +4 links | +8 links | global |
|---|---:|---:|---:|---:|---:|
| normal | 73.6 | 79.6 | **79.7** | 79.3 | 77.2 |
| 10% cells update/step | 70.4 | 78.2 | **78.9** | 78.5 | 77.6 |
| 10% dead | 71.9 | 78.4 | **78.8** | 78.5 | 77.2 |
| 30% dead | 65.8 | 73.2 | 74.8 | 75.1 | **75.7** |
| 50% dead | 52.7 | 60.2 | 64.3 | 67.0 | **73.3** |
| 50% region wiped + recovery | 71.8 | 78.7 | **79.1** | 78.3 | 76.1 |

Sync-trained local: 77.3% normal but 48.3% at 10% update rate; global sync 78.0%.

Findings: async training removes sensitivity to update order; a few fixed random
long-range links (small world) give the best accuracy of all variants and most of
global attention's tolerance to dead cells; heavy damage (50%) still scales with
link count. Hardware reading: mostly-local wiring + 2-8 long wires per cell.

DiffLogic CA (logic-gate rules) was killed separately (`difflogic_ca/README.md`):
hard circuit at chance on MNIST after one tuning round.
