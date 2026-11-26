# Wiring, not weights: dendritic structural plasticity in Transformer LMs

Exploratory study porting the structural-plasticity rule of Roy & Basu (2015, [arXiv:1512.01314](https://arxiv.org/abs/1512.01314)) — neurons with nonlinear dendrites, binary synapses, learning by rewiring — into the FFN of a character-level Transformer.

![Figure 1](fig1.png)

**Preliminary findings** (2-layer, d=128 char-LM, equal 32k first-layer synapses and ~233k trainable params; see [REPORT.md](REPORT.md), in Chinese):

- A first layer with **no trainable weights** — only ±1 synapses that are rewired online — reaches 2.115 bpc vs 2.107 for dense real weights with the same squared nonlinearity.
- Learning *where* to connect beats learning *how strongly* on a fixed sparse graph (2.115 vs 2.128).
- The paper's capacity-based rule for dendrite count (B_N, optimum m=16) is reversed for LMs: fewer, longer branches win; rewiring clusters sign-aligned, co-active inputs onto the same branch, bounded by (k−1)·ρ.
- Rewiring needs a "critical period" (plastic early, frozen later). It does not reduce catastrophic forgetting in a prose→code continual-learning test (negative result).

Small scale, few seeds, internal baselines only — see the report's limitations section before citing.

Code: `dsp.py` (model + rewiring rule), `runner.py` / `e*.json` (experiments), `mechanism.py` (branch-alignment analysis), `make_figures.py`.
