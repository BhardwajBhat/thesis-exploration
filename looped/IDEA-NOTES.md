# Looped models: current idea and open directions (2026-12-03)

## Where we are

Two directions survived the 2026-11-30 experiments:

1. **Vision fabric** (`vision_nca/`): asynchronously trained neural cellular automaton
   on an FPGA-like fabric; mostly-local wiring plus 2-4 fixed long links per cell.
   CIFAR-10 ~80% at 0.25M params; tolerant of random update order and light damage.
   Open kill test: matched-size CNN under the same faults; INT8/INT4 cell rule.
2. **Language fabric** (`looped/`): clockless, best-effort execution of
   recurrent-depth LMs with input injection (Huginn-style), reliable token memory.

## Key facts established

- **Loop form decides everything.** `h <- F(h)` (Ouro) does not settle; async costs
  +13-126% PPL. `h <- F(h, e)` (input re-injected every loop: Huginn, our 38M models)
  is contractive (Lipschitz 0.53-0.66), settles, and tolerates random update order.
- **Huginn-3.5B** (prelude 2 + core 4 x r + coda 2 layers; r = 32 by default,
  random ~32 in training, backprop through last ~8): every async schedule within
  +-0.1 PPL, path-independent, no retraining.
- **Async training** of our 38M looped LM gives "anytime" answers (PPL 57 vs 84 after
  one loop) and better tolerance of frozen/stale cells; final quality unchanged.
- **Lost tokens are unrecoverable** (~2x PPL at 30% dead positions, all variants):
  token identity must live in reliable memory.
- **Huginn KV cache** (`HuginnDynamicCache`): default keeps a separate KV slot per
  layer per loop (132 slots/token at r=32, never overwritten). Optional modes share or
  overwrite loop slots (compress-s modulo, compress-r grouped, compress-anchor).
  With adaptive exit, a token reads the *latest available* loop of earlier tokens
  (`latest-m4`), i.e. Huginn already tolerates stale KV.
- Huginn's authors connect the loop to diffusion LMs: a parallel sampler applies to
  the existing model without retraining (arXiv:2510.14961).

## Killed / taken (do not revisit without new evidence)

- Ouro-style async execution; Ouro learned exit gate (picks 4 loops for 90% of tokens).
- DiffLogic CA (logic-gate cells): hard circuit at chance on MNIST.
- Inkling looped-MoE expert reuse across passes (14.1 unique experts / 3 passes).
- Taken by prior work: adaptive-depth GPU batching (Continuous Depth Batching),
  exact loop kernel fusion (ExactLoop), fixed-loop KV260 accelerator with on-chip
  mixer weights (MixerLoop), cache holes in looped SSMs (CHASE).

## Open directions for looped models (to discuss)

| Direction | Why it might work | Cheap first test |
|---|---|---|
| Clockless/async fabric | Huginn tolerates async for free | Event-driven sim: stragglers, crashes, per-token convergence; does it save time/work? |
| Precision per loop (nested precision) | Contractive loops shrink errors; early loops may run at 4-bit, last loops at 8-bit; matches the KV260 nested bit-plane decoder | Quantize Huginn/Recurrent-TinyLlama core per loop; PPL vs bits schedule |
| Quantization tolerance of looped cores | Same contraction argument: errors are damped each loop | Our quant harness on a looped model vs its non-looped base |
| Loop KV-cache memory | KV grows with loop count (132 slots/token); compression modes exist | Measure PPL vs KV mode/budget at long context |
| Weight-stationary looped core on-chip | Small cores (86M-306M models) loop many times per weight load | Roofline: bytes per token vs loop count on KV260/VCK5000 |
| Hardware convergence detector / early exit | Huginn KL-exit uses 7-35 loops per token | Cheap on-chip signal (state displacement) vs KL exit |

Candidate small Huginn-style models: Recurrent-TinyLlama (~1.1B, HF, Huginn code),
IFM LoopedLM-P2 huginn-s (306M, several injection types, xLLM code),
joelogan/depth-recurrent-convergence (86M, own code).
