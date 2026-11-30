# Asynchronous / relaxation-based transformers: literature check (2026-11-30)

Context: `async_relax.py` showed that Ouro-1.4B's loop is not contractive and that
random-order (chaotic-relaxation) updates cost 13-126% PPL. This note checks what
is already known. Sources marked (summary) were read only through a search-result
summary, not the paper itself; re-check before citing.

## 1. Our negative result is expected, and there is a known fix

- **Think Shallow, Solve Deep** (arXiv:2608.18222, Aug 2026). Classifies a trained
  recurrent operator as *settling*, *marginal* or *drifting* from its finite-time
  dynamics. Gives a sufficient condition: once the per-step displacement is small
  relative to the decoder margin, the decoded answer can no longer change. Adding
  a single **terminal fixed-point objective** turns a drifting recurrence into a
  settling one and makes extra depth safe; removing it causes drift. They measure
  **Huginn-3.5B as non-settling**. Ouro behaves the same way in our test.
- **Path-independent equilibrium models** (Anil et al., NeurIPS 2022,
  arXiv:2211.09961). Models that converge to the same fixed point regardless of
  initial state exploit extra test-time compute better. Path independence is the
  property that asynchronous execution needs: the answer must not depend on the
  route taken to the fixed point.
- **Huginn reproduction** (Active AI Reading, Nov 2026): latent states orbit or
  spiral instead of converging, yet the decoded token stops changing after about
  11 trips. So *output* convergence can happen without *state* convergence. Our
  Ouro test measured both, and Ouro's outputs changed as well.
- **Equilibrium Language Models** (ICLR 2026) (summary): replace groups of layers
  with a fixed-point module solved for an equilibrium; reported 28% fewer
  parameters at 99% of dense accuracy. Evidence that fixed-point LMs are viable.

## 2. Trained asynchronous updates already work, outside language modelling

- **ViTCA, attention-based neural cellular automata** (NeurIPS 2022). Cells use
  localized self-attention and are trained with a 50% random update rate. The
  model adapts to other update rates at test time (convergence speed scales with
  the rate), stays stable over thousands of updates, and resists damage. A
  U-Net-based CA in the same study diverged.
- **Reasoning with Neural Cellular Automata** (arXiv:2609.36126, Sep 2026).
  Strictly local, asynchronously updated cells solve large mazes, Sudoku and
  ARC-AGI-1, generalize to longer rollouts and larger grids, recover from damage,
  and need stochastic perturbations in training. Stochasticity helps at test time.
- **TextNCA** (EMNLP Findings 2026). A 1D causal NCA language model with windowed
  attention and gated updates, **synchronous**. ~30M parameters: 60.3 PPL versus
  52.8 for a 6-layer transformer on WikiText-103; no evidence that iteration
  itself helps.

**Gap:** we found no language model trained and evaluated under asynchronous
(random-order, stale-neighbour) token updates.

## 3. Physical relaxation computing attention is an active, very recent area

- **Energy Transformer** (Hoover et al., NeurIPS 2023): a single recurrent block
  whose update is gradient descent on an engineered energy that includes
  attention; continuous-time dynamics have guaranteed energy descent. (summary)
  The paper does not establish convergence under asynchronous token updates.
- **Dense Associative Memories with Analog Circuits** (arXiv:2512.15002, MIT,
  Dec 2025): analog RC/crossbar implementation; inference time independent of
  model size; estimates tens to hundreds of ns; demonstrated only on XOR, a
  Hamming code and a toy binary language model.
- **Coupled Dynamical System for Sparsemax Attention** (arXiv:2611.28534, 21 Nov
  2026): exact sparsemax attention as the equilibrium of coupled ODEs, realized
  with Ising spins or Kuramoto oscillators; degrades gracefully under noise and
  low precision in simulation.
- Related: CAMformer (analog CAM attention, arXiv:2511.19740), analog gain-cell
  attention (Nature Computational Science 2025), Hopfield networks in non-volatile
  memory (arXiv:2610.19321).

## 4. Asynchronous-hardware and theory lineage

- Chaotic relaxation in asynchronous neurodynamics (Barhen and Gulati, JPL,
  IJCNN 1989 / Comput. Electr. Eng. 1993).
- Asynchronous fixed-point iteration with unbounded delays (Hannah and Yin,
  arXiv:1609.04746).
- Clockless spiking neuromorphic fabric on commercial FPGAs (arXiv:2605.16114);
  PASS asynchronous probabilistic processor (arXiv:2409.10325).

## Assessment

| Question | Status |
|---|---|
| Is an off-the-shelf looped LM a contractive "bounce"? | No: Ouro (our test) and Huginn (2608.18222) both non-settling |
| Can training make the loop settle? | Yes, a terminal fixed-point objective does it (2608.18222) |
| Do trained-async attention models work? | Yes, in vision and reasoning NCAs |
| Async-trained language model? | **Not found** |
| Hardware that relaxes to attention? | Analog and Ising-machine proposals, toy scale; no digital clockless token fabric |

The open, testable combination is: **a small looped LM trained with a terminal
fixed-point objective and random update masks, then evaluated under asynchronous
schedules and site damage.** If it matches its synchronous version, the
MFM-style "no clock, best-effort" execution of attention becomes plausible; if
not, the idea is dead for language.

Cheapest next steps:
1. **No training (minutes):** rerun `async_relax.py` on Huginn-3.5B, which was
   trained from random initial states. Measure output agreement, not just state
   distance. Expectation: better than Ouro, but not settling.
2. **Small training (hours on one A100):** ~30-60M-parameter looped LM (TextNCA
   scale) trained three ways: plain, + fixed-point objective, + fixed-point
   objective and 50% random update masks. Compare sync and async PPL and damage
   tolerance.
