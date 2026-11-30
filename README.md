**English** | [繁體中文](README.zh-TW.md)

# Wiring, Not Weights: Structural Plasticity in Spiking Dendritic Language Models

*Research overview · 2026-12-01 · Chun-Yung Yong Lo*

> **One sentence.** In dendritic spiking networks, learning *which inputs each synapse connects to* (with ±1 synapses and no trainable weight) works better than learning real-valued weights on the same sparse graph. The best dendritic neuron for language modelling has **one long branch**, the opposite of what the classical capacity theory recommends.

Inspired by Roy & Basu (2015), who showed that spiking neurons with binary synapses can learn purely by **forming and removing synapses** (structural plasticity, as in the brain), we ask whether that kind of learning works in a Transformer language model. We replace the first layer of each feed-forward block with dendritic neurons: each neuron has *m* nonlinear branches (b(z) = z² − 1), and each branch has *k* synapses that are fixed at ±1. The layer learns **only by rewiring**: periodically, each neuron drops its least useful synapse and connects to the best of 16 random candidates.

---

## Main findings

### 1. In spiking networks, learning the wiring beats learning weights

![Wiring vs weights](figures/fig_wiring_vs_weights.png)

On enwik8 (2-layer model, d=128), we compare three ways of training the same sparse layer: rewired ±1 wiring, real-valued weights on a fixed random graph with the same fan-in, and fixed ±1 wiring (no learning).

| Model | rewired ±1 wiring | real weights (fixed graph) | fixed ±1 wiring | wiring vs weights |
|---|---|---|---|---|
| ANN (GELU soma) | **2.291** | 2.316 | 2.334 | p=0.025 (n=3) |
| Hybrid SNN (LIF soma, spiking FFN) | **2.444** | 2.463 | 2.508 | p=0.030 (n=5) |
| Fully spiking Transformer | **2.774** | 2.793 | 2.838 | p=0.058 (n=3) |

*bits/byte, lower is better.* In every setting, 1-bit rewired synapses beat 32-bit real weights on the same number of connections. Fixed random wiring is always worst, so the wiring that is *learned* is what matters.

### 2. A local, brain-like learning rule works in SNNs (but not in ANNs)

The rewiring score above uses backpropagation. We also tried local rules that a neuron could compute itself: Hebbian (an STDP analogue), reward-modulated Hebbian (an R-STDP analogue) and a **three-factor rule** (presynaptic activity × the neuron's own derivative × a randomly projected, broadcast error signal, as in random e-prop).

- **ANN:** no local rule beats fixed wiring (three-factor 2.344 vs fixed 2.334).
- **Hybrid SNN:** the three-factor rule clearly beats fixed wiring (2.481 vs 2.508, p=0.014) and recovers about 40% of the gap to backprop-based rewiring.

So the spiking neuron's pseudo-derivative supplies a usable local learning signal that the ANN's derivative does not.

### 3. The wiring advantage holds at every number of spiking time steps

![Time steps](figures/fig_time_steps.png)

Sweeping the LIF time steps T = 1, 2, 4, 8, 16: more steps lower the loss of both models (2.51 → 2.40), and wiring beats weights at all five values (sign test p=0.03). The advantage does not grow with T.

### 4. A fully spiking Transformer needs decaying spiking attention

![Attention](figures/fig_attention.png)

When **every** layer, attention included, takes spikes, the common softmax-free spiking attention (Spikformer style) fails at causal language modelling. It stalls at 3.45 bits/byte, between a bigram (3.89) and a trigram (3.11) count model, so it uses almost no context. Ablations locate the problem in the attention, not in the spiking dendritic FFN: with real attention but spiking FFN inputs, the model reaches 2.75 after 2000 steps, against 3.52 for the original. Giving each head a **multi-scale causal decay** γ^(i−j) (as in RetNet and SpikeGPT's RWKV core) fixes most of it: **3.45 → 2.77**. The decay can be implemented as a leaky state, the same operation as a membrane leak.

### 5. Energy: up to about 0.4× of a dense ANN, at an accuracy cost

![Energy](figures/fig_energy.png)

Counting operations at 45 nm (multiply-accumulate 4.6 pJ, accumulate 0.9 pJ; attention projections and FFN, scores and embeddings excluded):

| Model | energy vs dense ANN | bits/byte |
|---|---|---|
| Dense ANN | 1.00× | 2.29 |
| ANN, rewired ±1 | 1.03× | 2.29 |
| Hybrid SNN | 0.76× (FFN alone: 0.29×) | 2.44 |
| **Fully spiking** | **0.41×**, no multiplications | 2.77 |

The ANN version saves memory (a synapse is an index plus a sign bit) but not energy. Spiking saves energy, at a cost of about 0.15 bits/byte (hybrid) or 0.48 bits/byte (fully spiking) at this small scale.

### 6. ANN baseline: rewiring alone matches dynamic sparse training

With the same nonlinearity, neurons and synapse count, rewired ±1 synapses **match RigL and SET**, which store a 32-bit weight per synapse:
- prose (3 seeds): 2.115 vs RigL 2.115 and SET 2.114;
- enwik8: 2.291 vs RigL 2.291 at the 2-layer size, and 1.906 vs RigL 1.898 (p=0.28) at the 4-layer size.

Both beat edge-popup and match or beat a dense layer with the same synapse budget. Rewiring works best as a **critical period**: plastic early in training, frozen late.

### 7. The best dendritic neuron has one long branch, the opposite of the capacity rule

![Branch law](figures/fig_branch_law.png)

Roy & Basu choose the number of branches by maximising the Boolean capacity of the neuron, which picks **m=16** branches of 4 synapses. In language models this is the **worst** choice on all three corpora (prose, Python code, enwik8). Decoupling branch count, branch length and synapse count across 10 configurations (panel b) shows that **the number of branches** sets the loss (R² = 0.79). Synapse count (R² = 0.18) and the number of pairwise input interactions (R² = 0.11) do not. A neuron with a single 16-synapse branch beats the recommended 64-synapse, 16-branch neuron (2.127 vs 2.181, p=0.024).

**Practical rule:** give each dendritic neuron one long nonlinear branch.

### 8. Why many branches hurt is still open (three hypotheses tested)

| Hypothesis | Test | Outcome |
|---|---|---|
| Long branches cluster correlated inputs | whitening the inputs removes all correlations | ✗ about 3/4 of the effect remains |
| Long branches cover more pairwise interactions | matched pair coverage, 2–4× different synapse counts | ✗ coverage does not predict loss |
| Averaging many branches Gaussianises the soma input (loss of selectivity) | (i) measure kurtosis; (ii) max-pool to restore the tail | (i) ✓ kurtosis ≈ 1/m; (ii) ✗ no improvement |

We report the falsified hypotheses as negative results.

---

## Limitations

- **Small scale.** 2–4 layers, d=128–256, 1M-character prose and 100M-byte enwik8, on a laptop (Apple M3). Whether these effects hold at the scale of modern spiking LMs (SpikeGPT, SpikeLM) is untested.
- 2–5 seeds per setting. Some p-values (p≈0.05–0.06) are borderline.
- Energy is estimated from operation counts, not measured on neuromorphic hardware. Memory traffic and attention-score costs are excluded.
- In the hybrid SNN, attention and the down-projection are conventional layers trained by backprop through surrogate gradients.

## Detailed reports

| Part | Content | English | 中文 |
|---|---|---|---|
| I | ANN: method, baselines (RigL / SET / edge-popup), scaling, critical period, capacity reversal | [docs/PART1.md](docs/PART1.md) | [docs/PART1.zh-TW.md](docs/PART1.zh-TW.md) |
| II | SNN: local learning rules, LIF somas, time-step sweep, fully spiking Transformer, energy | [snn/README.md](snn/README.md) | [snn/README.md#繁體中文](snn/README.md#繁體中文) |
| III | How long should a dendritic branch be? Clusterability, whitening, pair coverage, kurtosis | [theory/README.md](theory/README.md) | [theory/README.md#繁體中文](theory/README.md#繁體中文) |

## Reproduce

```bash
python -m venv .venv && .venv/bin/pip install torch numpy matplotlib
.venv/bin/python runner.py <config.json> 1          # e.g. snn/e11_spiking.json, snn/e17_fullsnn_decay.json, theory/e18_pairs.json
.venv/bin/python figures/make_overview_figs.py      # the figures above, from results/*.json
.venv/bin/python build_readme.py && .venv/bin/python snn/build.py && .venv/bin/python theory/build.py   # detailed reports
```

All numbers in this README come from `results/*.json`. The model is in `dsp.py`, and every experiment is a JSON config run by `runner.py`.

## Key references

Roy & Basu, *An online unsupervised structural plasticity algorithm for spiking neural networks*, IEEE TNNLS 2017 (arXiv:1512.01314) · Poirazi & Mel (2001) · Bellec et al. (2018) DEEP R; (2020) e-prop · Evci et al. (2020) RigL · Mocanu et al. (2018) SET · Ramanujan et al. (2020) edge-popup · Zhou et al. (2023) Spikformer · Zhu et al. (2023) SpikeGPT · Xing et al. (2024) SpikeLM · Sun et al. (2023) RetNet · Horowitz (2014).
