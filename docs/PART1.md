[← Project overview](../README.md) · **English** | [繁體中文](PART1.zh-TW.md)

# Wiring, Not Weights: Dendritic Structural Plasticity for Transformer Language Models

*Technical report · 2026-12-01 · Chun-Yung Yong Lo*

> **TL;DR.** We replace the first layer of every Transformer FFN with neurons that have nonlinear dendrites and **binary ±1 synapses with no trainable weight**; the layer learns only by *rewiring* (which input each synapse connects to), following the structural-plasticity rule of Roy & Basu (2015). At equal synapse count and fan-in, this matches dynamic-sparse-training baselines that store a 32-bit weight per synapse (RigL, SET), beats the weight-free supermask baseline (edge-popup) in 3 of 3 settings, and stays within 0.008 bits/byte of RigL on enwik8 at the larger scale. We also find that the paper's capacity-based rule for choosing the number of dendrites is *reversed* for language modelling, and explain why with a branch-alignment analysis.

---

## Abstract

Weight learning on a dense graph is the only form of learning in standard language models. Biological neurons additionally learn by **structural plasticity**, forming and eliminating synapses, and they process inputs through **nonlinear dendritic branches**. Roy & Basu (2015) turned both ideas into a hardware-friendly online rule (STDP-NRW) for spiking networks with binary synapses. We port this rule to the feed-forward layers of a character/byte-level Transformer (*DSP-FFN*): each neuron has *m* branches of *k* binary ±1 synapses with a squared branch nonlinearity, and learning in that layer happens only by swapping the least useful synapse of a neuron for the best of *n_R* random silent candidates, scored by a first-order estimate of the loss change. On a 1M-character prose corpus (3 seeds) DSP-FFN reaches 2.115 bits/char, compared with 2.115 for RigL, 2.114 for SET, 2.125 for edge-popup and 2.109 for dense real weights, all with the same nonlinearity and 32k first-layer synapses. On enwik8 it reaches 2.291 (2-layer) and 1.906 (4-layer) bits/byte, compared with 2.291/1.898 for RigL and 2.295/1.923 for a dense layer with the same synapse budget. A first-layer synapse costs log₂d + 1 bits and the layer needs no multiplications. Contrary to the capacity criterion B_N(m) used to choose *m* in the original work (optimum m=16), LM loss improves monotonically as branches become fewer and longer; rewiring measurably clusters sign-aligned, co-active inputs onto the same branch, and this clustering is bounded by (k−1)·ρ̄. Rewiring works best as a *critical period* (plastic early, frozen late). It does not reduce catastrophic forgetting (negative result).

## 1. Introduction

The FFN blocks hold about two thirds of a Transformer's parameters and are dense real-valued matrices. Two biological facts suggest a different design:

1. **Connectivity is the learned object.** Cortical neurons contact only a small fraction of potential partners, and learning continually forms and removes synapses (spine turnover).
2. **Neurons are not points.** Dendritic branches apply local nonlinearities before the soma sums them, so *which inputs share a branch* changes what the neuron computes.

Roy & Basu (2015) combined these ideas into the WTA-NNLD network: neurons with *m* dendrites × *k* binary synapses, b(z)=z²/x_thr, trained online and unsupervised by STDP-NRW rewiring. The line of work stayed on small pattern-classification tasks and analog hardware. **We ask whether learning *only* the wiring can replace weight learning inside a modern language model.**

**Contributions.**
- **DSP-FFN**, a drop-in FFN layer with ±1 synapses and no trainable weights, trained by a rate-based, first-order version of STDP-NRW (§3).
- **Comparison with external sparse-training baselines at equal synapse count and fan-in:** SET, RigL and edge-popup/supermask, on a prose corpus and on enwik8 at two model sizes (§5.1–5.2).
- **A reversal of the paper's design rule:** the capacity optimum m=16 is the *worst* choice for LMs. A branch-alignment analysis shows why (§5.3–5.4).
- **Training dynamics:** rewiring needs a critical period (§5.5). Two negative or confounding results are reported in full (§5.6).

## 2. Background and related work

**Structural plasticity with dendritic neurons.** Hussain, Liu & Basu (2015, *Neural Computation*) introduced learning the best *k*-of-*d* connections per branch of a binary-synapse dendritic neuron. Roy & Basu (2015/2017, *IEEE TNNLS*) made the rule online and unsupervised (STDP-NRW) in a WTA network. Follow-ups covered multiclass MNIST with about 7–20% of the synapses of other spiking classifiers (Hussain & Basu 2016, *Front. Neurosci.*), reservoirs (Roy & Basu 2016, *Neural Computation*), an analog VLSI chip with square-law dendrites and binary synapses (Bhaduri et al. 2018, *Neural Computation*) and synaptic rewiring on SpiNNaker (Bogdan et al. 2018, *Front. Neurosci.*). None of these addresses sequence modelling or language.

**Dynamic sparse training (DST).** SET (Mocanu et al. 2018) prunes the smallest-magnitude weights and regrows connections at random. RigL (Evci et al. 2020) regrows where the dense gradient is largest. Cannistraci-Hebb training (Zhang et al., NeurIPS 2025) regrows from network topology and matches dense LLaMA models up to 1B parameters at 30% density. All of these learn a **real-valued weight on every active connection**.

**Weight-free subnetworks.** Edge-popup/supermasks (Ramanujan et al. 2020) freeze random weights and learn a real-valued score for *every possible* edge with a straight-through estimator. Binary/ternary networks (BinaryConnect, TWN) quantise weights but keep a dense graph.

**Dendritic ANNs.** Active Dendrites (Iyer et al. 2022) and dendritic ANNs (Chavlis & Poirazi 2025, *Nat. Commun.*) show parameter efficiency from dendritic structure, using fixed connectivity and real weights. A recent perspective maps dendritic computation onto attention (*Nat. Commun.* 2026). The squared activation itself is known to help Transformers (Primer, So et al. 2021), which we control for.

**Gap.** To our knowledge, no prior work trains a language model whose FFN synapses are binary and weight-free and learned only by local structural rewiring onto nonlinear dendritic branches.

## 3. Method: DSP-FFN

**Layer.** The first FFN layer (d→H) is replaced by H neurons × m branches × k synapses. Synapse p on branch j is a pair (i_p, s_p): an input index i_p ∈ {1..d} and a sign s_p ∈ {±1}. Repeated inputs are allowed, which gives small integer effective weights as in the original model. We extend the paper's excitatory-only synapses to ±1 because Transformer activations are signed. With x = LayerNorm(h):

$$z_j=\frac{1}{\sqrt{k}}\sum_{p\in j}s_p\,x_{i_p},\qquad b_j=z_j^2-1,\qquad u=\frac{1}{m}\sum_j b_j,\qquad y=\mathrm{GELU}(g\,u+\theta),$$

followed by the usual dense down-projection. b(z)=z²/x_thr − 1 with x_thr=E[z²]=1 is the paper's square-law branch, centred. The per-neuron gain *g* and bias θ play the role of intrinsic excitability. **The layer has no synaptic weights to train.**

**Fitness.** Place a virtual weight W[i,j] at every (input, branch) position. Its gradient ∂L/∂W[i,j] = Σ_t x_i · ∂L/∂z_j is *presynaptic activity × postsynaptic error*, the rate-based analogue of the paper's pre-trace × post-spike correlation. We keep an EMA G ← βG + (1−β)∂L/∂W. To first order,

$$\Delta L_{\text{remove }p}= +s_p\,G[i_p,j]\;\Rightarrow\;f_p=-s_p\,G[i_p,j],\qquad \Delta L_{\text{add }(i',s')}=-|G[i',j]|\ \text{with}\ s'=-\operatorname{sign}G[i',j].$$

**Rewiring (STDP-NRW analogue).** Every R steps, each neuron tags its single lowest-fitness synapse, samples n_R random silent candidates *on that branch*, and swaps the synapse for the best candidate if the predicted loss decrease is larger. Settings: R=50, n_R=16, β=0.99. Rewiring stops at 50% of training (§5.5).

**Budget matching.** Every sparse model uses H=2d neurons with fan-in k=d/2 (density 50%). The dense reference uses H=d with full fan-in. All therefore have the same number of first-layer synapses (32,768 at d=128, 262,144 at d=256) and the same squared soma. Baselines (`MaskedFFN` in `dsp.py`) keep the fan-in constant per neuron:
- **SET / RigL:** every 100 steps, drop the fraction α·½(1+cos πt/T_stop) of the smallest-|w| connections per neuron (α=0.3, T_stop=0.75·T), regrow at random positions (SET) or at the largest dense gradient (RigL), new weights =0;
- **Edge-popup:** frozen random ±1 weights, a learned score for each of the d·H possible edges, top-k per neuron with a straight-through estimator.

## 4. Experimental setup

| | Prose (§5.1, 5.3–5.6) | enwik8 (§5.2) |
|---|---|---|
| Data | docstrings of the CPython stdlib, 1.07M chars, 90/10 split | standard 90M/5M/5M byte split, vocab 256 |
| Model | 2 layers, d=128, 4 heads, ctx 64 | S: 2 layers, d=128, 4 heads · M: 4 layers, d=256, 8 heads; ctx 128 |
| Training | 2000 steps, batch 64 | 4000 steps, batch 64 |
| Seeds | 3 (2 for some ablations) | 3 |

Common settings: AdamW (lr 3e-3, wd 0.01), 200-step warm-up, cosine decay to 10%. Metric: validation bits per char/byte on 40 fixed batches. Hardware: one Apple M3 (MacBook Air, MPS). The enwik8 runs use fused attention, bf16 autocast and (for some runs) `torch.compile`; we checked that these leave the fitness gradients unchanged.

## 5. Results

![Figure 2](../figures/fig2.png)

*Figure 2. (a) Prose, 3 seeds, equal synapses and fan-in. (b) enwik8: difference to the dense layer with the same synapse budget, at two model sizes.*

### 5.1 Comparison with sparse-training baselines (prose, 3 seeds)

| First FFN layer | Stored per synapse | Trainable | bits/char |
|---|---|---|---|
| Dense, all-to-all | 32-bit weight | 232,544 | 2.109 ± 0.006 |
| SET (Mocanu 2018) | index + 32-bit weight | 265,824 | 2.114 ± 0.008 |
| RigL (Evci 2020) | index + 32-bit weight | 265,824 | 2.115 ± 0.005 |
| Sparse fixed, real weights | index + 32-bit weight | 265,824 | 2.122 ± 0.008 |
| Edge-popup (Ramanujan 2020) | 32-bit score per *possible* edge | 298,592 | 2.125 ± 0.006 |
| Binary ±1, fixed wiring | index + 1 bit | 233,056 | 2.144 ± 0.015 |
| **Binary ±1, rewired (ours)** | **index + 1 bit** | 233,056 | **2.115 ± 0.006** |

Binary rewiring **ties RigL and SET**, which store a 32-bit weight on every connection, and **beats edge-popup**, the only other weight-free method. Edge-popup needs a learned score for each of the 2× as many *possible* edges, trained by backprop. Without rewiring, the same binary layer is clearly worse (2.144), so the gain comes from the learned wiring.

### 5.2 Scaling to enwik8

| Method | S (2L, d=128) bits/byte | M (4L, d=256) bits/byte |
|---|---|---|
| Dense, all-to-all (real w) | 2.295 ± 0.010 | 1.923 ± 0.006 |
| Sparse fixed (real w) | 2.316 ± 0.010 | – |
| RigL (real w) | 2.291 ± 0.021 | **1.898 ± 0.010** |
| Edge-popup (scores) | 2.340 ± 0.002 | 1.918 ± 0.015 |
| Binary ±1, fixed | 2.334 ± 0.010 | – |
| **Binary ±1, rewired (ours)** | **2.291 ± 0.008** | 1.906 ± 0.005 |

At S, binary rewiring (2.291) is tied with RigL for the best result, ahead of the dense layer, sparse-fixed, edge-popup, binary-fixed. At M, binary rewiring (1.906) is behind only RigL (1.898, 0.008 better), and ahead of the dense layer, edge-popup. At both scales, rewiring improves on the same layer with fixed random wiring (2.334 at S; binary-fixed was not run at M). Welch t-tests of binary rewiring against RigL (n=3 seeds each): S: t=-0.05, p=0.96; M: t=1.30, p=0.28. Neither difference is significant at p<0.05.

### 5.3 The capacity rule for dendrite count is reversed

Roy & Basu choose *m* by maximising Mel's capacity B_N(m), the number of distinct Boolean functions the neuron can realise. For d=128 and s=mk=64, B_N peaks at **m=16** (331.5 bits, compared with 171.7 at m=1). In a language model:

| m (k) | 1 (64) | 4 (16) | 8 (8) | 16 (4) |
|---|---|---|---|---|
| fixed wiring | 2.144 | 2.168 | 2.166 | 2.200 |
| rewired | **2.115** | 2.132 | 2.142 | 2.181 |

The loss gets monotonically worse as branches become more numerous and shorter, the opposite of the B_N ranking. A sweep with fixed wiring out to m=64 continues the trend (2.153 at m=1, 2.256 at m=64).

### 5.4 Mechanism: rewiring clusters aligned inputs onto a branch

We define branch alignment a_j = s_jᵀ C s_j / k, where C is the correlation matrix of the FFN input. a_j equals Var(z_j) for standardised inputs and is 1 for independent inputs.

| | m=1 | m=4 | m=8 | m=16 |
|---|---|---|---|---|
| rewired | 1.52 | 1.12 | 1.04 | 1.00 |
| rewired, synapses shuffled across branches within each neuron | 1.52 | 1.02 | 1.00 | 1.00 |
| fixed random wiring (after training) | 1.12 | – | 1.01 | 1.01 |
| fresh random wiring | 0.98 | 1.00 | 1.00 | 1.00 |

- Rewiring increases alignment from 1.12 (fixed wiring) to 1.52 at m=1.
- At m=4 the within-neuron shuffle removes most of the excess (1.12 → 1.02). Rewiring therefore does not only select good inputs; it **places them on the same branch**. This is the clustering of correlated inputs on one dendrite that Roy & Basu describe, here measured directly.
- Since a−1 ≈ (k−1)·ρ̄ (ρ̄ = mean signed correlation within a branch), the benefit of clustering is bounded by the branch length *k*. That explains §5.3: short branches have no room to cluster. B_N counts memorisation capacity, whereas LM generalisation depends on pooling *correlated* features under one nonlinearity.
- Even fixed wiring rises to a=1.12: the upstream attention/embedding layers adapt the representation to the random wiring (co-adaptation).
- **Update (Part III):** a whitening control weakens the explanation in the first bullet. With decorrelated FFN inputs, about 3/4 of the long-branch advantage remains, so clustering is real but not its main cause. See [theory/README.md](../theory/README.md).

### 5.5 Training dynamics: a critical period

| Rewiring schedule (m=8) | bits/char |
|---|---|
| every 10 steps, fitness EMA ≈ 20 steps | 2.231 |
| every 50 steps, EMA ≈ 100 steps | 2.163 |
| every 50 steps, EMA ≈ 100 steps, **frozen after 50% of training** | **2.142 ± 0.004** |
| no rewiring | 2.166 |

Fast rewiring *hurts*, because the down-projection cannot track the changing features. The best schedule is plastic early and frozen late, like a developmental critical period.

**Should the rewiring budget scale with branch length?** With one swap per neuron every 50 steps for half of training, a neuron can replace up to 62% of its synapses at S (k=64) but only 31% at M (k=128). This could explain the small M gap to RigL. Halving the interval at M equalises the budget:

| Rewiring interval at M (k=128) | max. fraction of a neuron's synapses replaced | bits/byte |
|---|---|---|
| every 50 steps (default) | 31% | 1.906 ± 0.005 |
| **every 25 steps (scaled with k, = S budget)** | 62% | 1.902 ± 0.011 |
| every 12 steps | 130% | 1.918 (n=1) |

Scaling the budget with k helps slightly (Welch p=0.62 vs the default, not significant) and narrows the gap to RigL to 0.004 bits/byte. Rewiring faster still hurts again (every 12 steps). The optimum is an inverted U, consistent with the critical-period result, and the rewiring budget is not the main bottleneck at this scale. *This is a post-hoc tuning of our method only*, so the default (R=50) numbers are the ones used in §5.2; a fair comparison would tune RigL's update interval too. Almost every tagged synapse found a better candidate (swap acceptance ≥98% in all rewiring runs, 100% at M), so a stricter acceptance margin is a natural next ablation.

### 5.6 Negative and confounding results

- **Squared activation confound.** A squared soma alone helps a dense FFN (GELU 2.143 → squared 2.107), consistent with Primer. All headline comparisons therefore use the *squared* dense layer as reference.
- **Continual learning.** Training on prose for 1500 steps and then code for 1500 steps, forgetting on prose is 0.73–0.79 bits/char for every model (dense, fixed, always-rewiring, critical period, sparse real weights). Rewiring only the first FFN layer does not protect old knowledge, since attention and down-projections are still overwritten. Always-rewiring does learn the new task best (2.023 compared with 2.031–2.062 for the others).

## 6. Discussion and limitations

**What the results support.** In the settings tested, a Transformer FFN layer with weight-free binary synapses, learned only by local rewiring, performs on par with state-of-the-art dynamic sparse training that stores real weights, and beats a weight-free supermask baseline in most settings. Per synapse this needs log₂d+1 bits instead of an index plus a 32-bit float, and the first layer needs no multiplications. *Caveat:* the down-projection still multiplies, over 2× as many neurons, so the ANN version's estimated FFN energy is 1.10× that of a dense FFN. Only the spiking version (Part II) turns this into a saving, at 0.29×. That makes it a natural fit for address-event neuromorphic hardware and in-memory computing, the target of the original paper. The finding that the optimal dendrite is long, governed by input correlation rather than capacity, is a concrete design rule for such hardware.

**Limitations.**
1. **Scale.** The largest model has about 1.75M parameters and was trained for 4000 steps on one laptop GPU. Our bits/byte numbers are far from the enwik8 state of the art. These are controlled comparisons, not competitive models.
2. **Statistics.** 3 seeds per setting. Differences between the top methods (≤0.01) are of the same order as the seed-to-seed spread; ≥5 seeds and confidence intervals are needed before claiming a ranking among them.
3. **Baselines.** Not yet compared: CHT/CHTss, ternary/binary-weight networks, and a dense layer with matched *parameters* rather than matched synapses.
4. **Only the first FFN layer** is binary. Attention and down-projections remain dense and real-valued.
5. Speed/energy gains are argued from operation counts, not measured on hardware.

**Next steps.** ≥5 seeds with confidence intervals; 3+ model sizes up to ~100M parameters on a real GPU; add CHT and ternary baselines; make the down-projection binary as well; run DSP-FFN on actual neuromorphic hardware or an FPGA.

## 7. Follow-up parts

### Part II: spiking and local learning

This report is about an ANN whose rewiring fitness uses backprop. [Part II (`snn/`)](../snn/README.md) moves closer to the original paper by replacing the fitness with **local rules** and the soma with **LIF spiking neurons** (enwik8 S, 5 seeds for the spiking runs):
- In the ANN, no local rule (Hebbian, R-STDP, three-factor with broadcast error) beats fixed wiring. Rewiring only helps with an accurate fitness.
- With spiking somas, learned 1-bit wiring beats real weights on the same sparse graph (p=0.030), and this holds at every number of time steps T=1–16. The local three-factor rule improves on fixed wiring (p=0.014) and comes close to real weights trained by backprop (p=0.061).
- The spiking binary FFN is multiplication-free, at an estimated 0.29× the FFN energy of a dense ANN (the ANN version of Part I: 1.10×), for a cost of about 0.15 bits/byte.
- In a **fully spiking** Transformer, softmax-free spiking attention fails at causal LM (only bigram–trigram context). Multi-scale causal decay fixes most of it (3.45 → 2.77 bits/byte, 3 seeds; rewired wiring beats fixed wiring, p=0.001, and real weights, p=0.058), at an estimated 0.41× the block energy of the ANN. See [snn/README.md](../snn/README.md) §Stage 4.

### Part III: how long should a dendritic branch be?

[Part III (`theory/`)](../theory/README.md) tests §5.3 on three corpora (prose, Python code, enwik8). Few long branches win everywhere (m=1–2; the m=16 chosen by the capacity rule is worst on every corpus). A data criterion designed in advance, *clusterability* B(k) = (k−1)ρ\*(k), predicts the ranking but fails a magnitude test. It is falsified as the explanation by a whitening control: with decorrelated inputs, about 3/4 of the long-branch advantage remains. A second hypothesis, *pairwise-interaction coverage* m·k(k−1)/2, was then tested directly and also falsified. Decoupling m, k and synapse count shows that the **number of averaged branches** is what hurts (R² 0.79 for log m vs 0.18 for log synapses). A single 16-synapse branch beats the 64-synapse, 16-branch neuron that the capacity rule recommends (p=0.024). Many-branch neurons have Gaussianised soma inputs (kurtosis ≈ 1/m, confirmed), but restoring the tail with max-pooling does not help, so that mechanism is falsified as a sufficient cause and the cause remains open.

## 8. Reproducibility

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python torch numpy matplotlib
.venv/bin/python build_data.py && .venv/bin/python build_code.py      # prose / code corpora from the local stdlib
curl -LO http://mattmahoney.net/dc/enwik8.zip && mkdir -p data/enwik8_dl && unzip enwik8.zip -d data/enwik8_dl
.venv/bin/python runner.py e6.json 1        # baselines; also e1 e1b batch2 e4 e5 e7 (.json)
.venv/bin/python -I mechanism.py && .venv/bin/python make_figures.py && .venv/bin/python make_fig2.py
.venv/bin/python build_readme.py            # regenerates both READMEs from results/*.json
```

Code: `dsp.py` (model, rewiring rule, baselines), `runner.py` (job queue), `analyze.py` (summary), `mechanism.py` (branch alignment), `make_figures.py` / `make_fig2.py` (figures). Every result JSON is in `results/`. Run one job at a time on an 8 GB machine.

![Figure 1](../figures/fig1.png)

*Figure 1. (a) Main comparison on prose. (b) Dendrite count, fixed vs rewired, against the B_N optimum. (c) Branch alignment: rewired vs shuffled vs random.*

## References

- Roy, S. & Basu, A. An online unsupervised structural plasticity algorithm for spiking neural networks. *IEEE TNNLS* 28(4), 2017 (arXiv:1512.01314).
- Hussain, S., Liu, S.-C. & Basu, A. Hardware-amenable structural learning for spike-based pattern classification using a simple model of active dendrites. *Neural Computation* 27(4), 2015.
- Hussain, S. & Basu, A. Multiclass classification by adaptive network of dendritic neurons with binary synapses using structural plasticity. *Front. Neurosci.* 10:113, 2016.
- Roy, S. & Basu, A. An online structural plasticity rule for generating better reservoirs. *Neural Computation* 28(11), 2016.
- Bhaduri, A. et al. Spiking neural classifier with lumped dendritic nonlinearity and binary synapses: a current mode VLSI implementation and analysis. *Neural Computation* 30(3), 2018.
- Bogdan, P. A. et al. Structural plasticity on the SpiNNaker many-core neuromorphic system. *Front. Neurosci.* 12:434, 2018.
- Mocanu, D. C. et al. Scalable training of artificial neural networks with adaptive sparse connectivity inspired by network science. *Nat. Commun.* 9, 2018.
- Evci, U. et al. Rigging the lottery: making all tickets winners. *ICML* 2020.
- Ramanujan, V. et al. What's hidden in a randomly weighted neural network? *CVPR* 2020.
- Zhang, Y. et al. Brain network science modelling of sparse neural networks enables Transformers and LLMs to perform as fully connected. *NeurIPS* 2025.
- Chavlis, S. & Poirazi, P. Dendrites endow artificial neural networks with accurate, robust and parameter-efficient learning. *Nat. Commun.* 16:943, 2025.
- Iyer, A. et al. Avoiding catastrophe: active dendrites enable multi-task learning in dynamic environments. *Front. Neurorobot.* 2022.
- So, D. R. et al. Primer: searching for efficient Transformers for language modeling. *NeurIPS* 2021.
- Poirazi, P. & Mel, B. W. Impact of active dendrites and structural plasticity on the memory capacity of neural tissue. *Neuron* 29, 2001.
