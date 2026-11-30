# Part II · Toward a spiking, locally-learned version / 第二部分：邁向脈衝化與局部學習

*Technical report, Part II · 2026-11-30, updated 2026-12-01 · enwik8, 2-layer d=128 model, 3–5 seeds per setting*

**English** · [繁體中文](#繁體中文)

## Why

Part I (the [Part I report](../docs/PART1.md)) is an **ANN**. Its neurons output real numbers, and the rewiring fitness is the **backpropagated** gradient of a virtual weight. Roy & Basu (2015) instead used **spiking** neurons with an **unsupervised, local** STDP-based fitness. Part II closes this gap in two stages:

| Stage | What changes | Question |
|---|---|---|
| **1. Local fitness** (ANN) | The rewiring score no longer uses backprop. Candidates: two-factor Hebbian (pre × post covariance, the STDP analogue), reward-modulated Hebbian (R-STDP analogue), a **three-factor rule**: pre × local post-derivative × a *fixed random projection of the output error* broadcast to all neurons (the random e-prop / DFA idea), and random rewiring as a control | Can the wiring be learned with a local rule, and how much does it cost relative to backprop? |
| **2. Spiking dendritic FFN** | The soma becomes a leaky integrate-and-fire neuron (T=4 steps, soft reset, fast-sigmoid surrogate gradient); the FFN output is spikes. Fitness: surrogate gradient or the three-factor rule with the LIF pseudo-derivative (e-prop-style eligibility) | Does wiring-only learning survive spiking, and what is the estimated synaptic-operation energy? |

In stages 1–3 the rest of the Transformer (attention, down-projection) is still a conventional ANN trained by backprop, so they use a **hybrid** model. Stage 3 sweeps the number of time steps T. Stage 4 makes the **whole Transformer spiking** (attention included).

## Related work (search, 2026-11-30)

- **Spiking LMs:** SpikeGPT (Zhu et al. 2023; enwik8, 46M), SpikeLM (Xing et al., ICML 2024), SpikeLLM (Xing et al., ICLR 2025), SpikingLM (Liang et al., ICML 2026), BiSpikCLM (2026). All of them learn **weights** by surrogate-gradient backprop or distillation; none learns **connectivity**.
- **Local / structural plasticity in SNNs:** DEEP R (Bellec et al. 2018); e-prop (Bellec et al. 2020, *Nat. Commun.*), a three-factor rule with eligibility traces and broadcast learning signals; reward-modulated STDP (Frémaux & Gerstner 2010, 2016); a GPU framework for e-prop with DEEP R rewiring (2025); the three-factor learning survey (Mazurek et al., *Patterns* 2025). These are evaluated on classification or control, not on language modelling.
- **Energy metric:** following SpikeLM and others, we count accumulate (AC, 0.9 pJ) vs multiply-accumulate (MAC, 4.6 pJ) operations at 45 nm (Horowitz 2014).

**Gap:** we found no work that learns the *wiring* of spiking dendritic neurons in a language model, either with a local rule or with any other.

## Results

**TL;DR.** (1) In the ANN, no local rule beats fixed wiring: rewiring only helps when the fitness is accurate (backprop). (2) After **spiking** the soma (LIF), learning the wiring still beats learning real weights on the same sparse graph (2.444 vs 2.463, n=5, p=0.030), and the **local three-factor rule** now improves on fixed wiring (2.481 vs 2.508, p=0.014). It comes close to real weights trained by backprop but does not quite match them (p=0.061). (3) The spiking binary FFN needs **no multiplications** and an estimated **0.29×** the FFN energy of a dense ANN, at a cost of about 0.15 bits/byte. (4) The wiring advantage holds at **every** number of time steps T=1–16 (5/5), while more time steps lower the loss of both. (5) In a **fully spiking** Transformer, softmax-free spiking attention (Spikformer-style) fails at causal language modelling; adding multi-scale causal decay largely fixes it (see Stage 4).

### Stage 1

| Rewiring fitness | local? | bits/byte |
|---|---|---|
| backprop gradient (Part I) | no | 2.291 ± 0.008 |
| *no rewiring (fixed wiring)* | – | 2.334 ± 0.010 |
| three-factor: pre × local derivative × random broadcast error | yes | 2.344 ± 0.015 |
| three-factor + stricter margin + longer averaging | yes | 2.346 ± 0.018 |
| random rewiring | – | 2.362 ± 0.017 |
| reward-modulated Hebbian (R-STDP analogue) | yes | 2.374 ± 0.013 |
| Hebbian (STDP analogue) | yes | 2.379 ± 0.009 |

### Stage 2

| Soma / learning | bits/byte | spike rate |
|---|---|---|
| ANN soma (GELU), rewiring by backprop (Part I) | 2.291 ± 0.008 | – |
| LIF, rewiring by surrogate gradient | 2.444 ± 0.008 (n=5) | 0.24 |
| LIF, rewiring by three-factor rule (local) | 2.481 ± 0.013 (n=5) | 0.20 |
| LIF, fixed binary wiring | 2.508 ± 0.013 (n=5) | 0.18 |
| LIF, fixed sparse wiring + real weights | 2.463 ± 0.013 (n=5) | 0.20 |

### Energy (FFN only, per token, 45 nm)

| FFN variant | MACs / token | ACs / token | energy / token (nJ) | vs dense |
|---|---|---|---|---|
| Dense FFN, squared (H=d) | 65,536 | 0 | 301.5 | 1.00× |
| RigL / SET, real weights (H=2d, k=d/2) | 98,304 | 0 | 452.2 | 1.50× |
| Binary ±1 rewired, ANN soma (ours, Part I) | 65,536 | 32,768 | 331.0 | 1.10× |
| Sparse real weights, LIF soma (T=4, rate 0.20) | 32,768 | 53,439 | 198.8 | 0.66× |
| Binary ±1 rewired, LIF soma (T=4, rate 0.24) | 0 | 97,080 | 87.4 | 0.29× |

### Stage 3

| T | wiring (surrogate-gradient rewiring) | real weights (fixed sparse graph) | wiring advantage | spike rate (wiring / weights) |
|---|---|---|---|---|
| 1 | 2.508 ± 0.039 (n=2) | 2.521 ± 0.025 (n=2) | +0.013 | 0.29 / 0.23 |
| 2 | 2.479 ± 0.025 (n=2) | 2.509 ± 0.017 (n=2) | +0.030 | 0.18 / 0.15 |
| 4 | 2.444 ± 0.008 (n=5) | 2.463 ± 0.013 (n=5) | +0.019 | 0.24 / 0.20 |
| 8 | 2.419 ± 0.009 (n=2) | 2.432 ± 0.012 (n=2) | +0.012 | 0.28 / 0.23 |
| 16 | 2.402 ± 0.011 (n=2) | 2.412 ± 0.012 (n=2) | +0.010 | 0.29 / 0.24 |

### Stage 4

| Attention | FFN learning | bits/byte | attn-output spike rate |
|---|---|---|---|
| spiking, plain causal sum | rewired binary wiring | 3.450 ± 0.001 | 0.68 |
| spiking, plain causal sum | real weights | 3.459 ± 0.002 | 0.69 |
| spiking, plain causal sum | fixed binary wiring | 3.469 ± 0.001 | 0.69 |
| spiking, multi-scale decay | rewired binary wiring | 2.774 ± 0.009 | 0.56 |
| spiking, multi-scale decay | real weights | 2.793 ± 0.009 | 0.56 |
| spiking, multi-scale decay | fixed binary wiring | 2.838 ± 0.006 | 0.57 |

### Energy, whole blocks (projections + FFN), 45 nm

| model (projections + FFN, 2 layers) | MACs / token | ACs / token | energy / token (nJ) | vs ANN |
|---|---|---|---|---|
| ANN reference: real attention projections + dense FFN (H=d) | 196,608 | 0 | 904.4 | 1.00× |
| Fully spiking, decayed attention, rewired binary FFN | 0 | 412,709 | 371.4 | 0.41× |
| Fully spiking, decayed attention, fixed binary FFN | 0 | 381,590 | 343.4 | 0.38× |

**Statistics (Welch t-tests; spiking runs n=5, ANN runs n=3).** Spiking, wiring vs real weights: p=0.030; spiking, wiring vs fixed: p<0.001; spiking, three-factor vs fixed: p=0.014; spiking, three-factor vs real weights: p=0.061 (weights better); ANN, three-factor vs fixed: p=0.43. (With n=3 these were 0.004, 0.0003, 0.051 and 0.20; the extra two seeds weaken the first and strengthen the third.)

### Interpretation

1. **Fitness quality decides whether rewiring helps.** Each swap perturbs the downstream down-projection. In the ANN, the noisy local signals (Hebbian, R-STDP, three-factor) produce swaps whose benefit does not cover that cost. Pure Hebbian is even worse than random, because it clusters *correlated* inputs that are redundant rather than predictive. A stricter swap margin with longer averaging did not fix this (2.346 ± 0.018, n=3).
2. **Spiking changes the picture.** With LIF neurons, fixed random wiring is much worse (2.508), so a good wiring is worth more. The LIF pseudo-derivative also makes a sharper local "post" term than the GELU derivative. The three-factor rule, which uses only presynaptic activity, the neuron's own pseudo-derivative and a broadcast, randomly projected error, recovers about 40% of the gap between fixed wiring and surrogate-gradient rewiring. This is the first configuration in this project where **rewiring without backprop** helps.
3. **Wiring beats weights more clearly in SNNs** than in ANNs: with LIF somas, 1-bit rewired synapses beat 32-bit real weights on the same fan-in (p=0.030, n=5), and Stage 3 shows the sign of this advantage is the same at every T.
4. **Energy.** The ANN version of Part I has no energy advantage (1.10× dense), because its down-projection still uses MACs over 2× more neurons. In the spiking version both FFN layers are accumulate-only, and the down-projection is only touched by spikes (rate about 0.2), which gives 0.29× dense.

### Stage 3: number of time steps (direction B)

More time steps make the spike count a finer code, and every configuration improves from T=1 to T=16 (wiring: 2.508 → 2.402). The **wiring advantage** (real-weight loss minus rewired-binary loss) is positive at every T (+0.013, +0.030, +0.019, +0.012, +0.010). Individually only T=4 (n=5) is significant; the others have n=2. A sign test over the five independent T values gives p=0.03 (one-sided, 5/5). The advantage does not grow with T. If anything it shrinks slightly at large T, where spikes approach rate-coded real values and the setting moves back toward the ANN, in which wiring and weights are closer. The rewired models fire more (rate 0.28–0.29 against 0.23–0.24 at T≥8), which raises their energy cost a little.

### Stage 4: a fully spiking Transformer (direction C)

Here **every** layer receives ternary spikes: the attention block (q, k, v, output) and the dendritic FFN's input. Attention is softmax-free (Spikformer style, with a causal mask), and the residual stream stays real-valued and receives the T-step mean.

**Plain spiking attention fails.** With the plain causal sum A·V, all three FFN variants stall at about 3.45–3.47 bits/byte. That is between a bigram (3.89) and a trigram (3.11) count model on the same split, so the model uses only a couple of bytes of context. Diagnostics (seed 0):

| variant (2000 steps unless noted) | bits/byte |
|---|---|
| spiking attention, plain causal sum | 3.516 |
| + causal mean instead of sum (1000 steps) | 3.704 (worse) |
| **real softmax attention**, spiking FFN input (ablation) | **2.751** |
| spiking attention with **multi-scale causal decay** γ_h^(i−j), γ_h = 1 − 2^−h | 2.959 |

So the bottleneck is the spiking attention, not the spiking dendritic FFN. Without softmax, every past position contributes with the same weight, and the current position cannot single out recent context. A per-head exponential decay (as in RetNet and the RWKV core of SpikeGPT) restores a recency bias. It can be implemented as a leaky recurrent state, the same operation as the LIF membrane leak.

**Results with decayed spiking attention (4000 steps):** rewired binary FFN 2.774 ± 0.009 (n=3), real weights 2.793 ± 0.009 (n=3), fixed binary wiring 2.838 ± 0.006 (n=3). Rewiring vs fixed wiring: p=0.001. Rewiring vs real weights: p=0.058. The ranking is the same as in Parts I–II (rewired wiring < real weights < fixed wiring). With n=3, wiring vs fixed wiring is significant and wiring vs real weights (0.020 bits/byte) is borderline. Full spiking costs about 0.48 bits/byte relative to the ANN of Part I (2.291), compared with 0.15 for the hybrid model.

**Energy.** Counting the projections and FFNs of both blocks (attention scores and the embedding/head excluded), the fully spiking model needs no MACs and an estimated 0.41× the energy of the real-valued reference (table above). The attention-score cost scales with context length in both models; in the spiking model it is ternary and accumulate-only, apart from the decay, which is one multiply per state entry per step (like a membrane leak).

### Limitations

- **Hybrid model (stages 1–3).** Attention, embeddings and the down-projection are ANN components trained by backprop through surrogate gradients. Only the FFN's first layer and soma are spiking, and only the *rewiring* signal is local.
- Direct (analog) input coding into the spiking layer, one model size, 2–5 seeds.
- Energy is estimated from operation counts (45 nm; AC 0.9 pJ, MAC 4.6 pJ) for the FFN only. Memory access and the attention block are not included.
- The spiking model loses about 0.15 bits/byte compared with the ANN, a typical SNN gap. Closing it (more time steps, learnable thresholds, bipolar spikes as in SpikeLM) is future work.

### Reproduce

```bash
.venv/bin/python runner.py snn/e10_local.json 1      # stage 1 (local rules, ANN)
.venv/bin/python runner.py snn/e11_spiking.json 1    # stage 2 (LIF)
.venv/bin/python runner.py snn/e12_efb_tuned.json 1  # stricter margin + longer averaging
.venv/bin/python runner.py snn/e14_Tsweep.json 1     # stage 3 (T sweep; also seeds 3-4 at T=4)
.venv/bin/python runner.py snn/e15_fullsnn.json 1    # stage 4, plain spiking attention (fails)
.venv/bin/python runner.py snn/e17_fullsnn_decay.json 1  # stage 4, decayed spiking attention
.venv/bin/python snn/build.py                        # regenerates this README from results/*.json
```

---

## 繁體中文

### 為什麼要做第二部分

第一部分（[第一部分報告](../docs/PART1.zh-TW.md)）是 **ANN**：神經元輸出實數，換線的適應度用的是**反向傳播**的梯度。Roy & Basu (2015) 原本的設計則是**脈衝**神經元，搭配**非監督、局部**的 STDP 適應度。第二部分分兩個階段縮小這個差距：

| 階段 | 改變了什麼 | 要回答的問題 |
|---|---|---|
| **1. 局部適應度**（ANN） | 換線分數不再用反向傳播。候選規則有四種：兩因子 Hebbian（突觸前 × 突觸後共變，STDP 的對應版）；獎勵調節 Hebbian（R-STDP 的對應版）；**三因子規則**（突觸前 × 局部突觸後導數 × 一個*固定隨機投影*的輸出誤差廣播訊號，也就是 random e-prop／DFA 的想法）；以及隨機換線作為對照 | 接線能不能只靠局部規則學會？和反向傳播相比差多少？ |
| **2. 脈衝樹突 FFN** | 細胞體改成漏電積分放電（LIF）神經元：T=4 步、軟重置、fast-sigmoid 代理梯度，FFN 的輸出變成脈衝。適應度用代理梯度，或用以 LIF 偽導數為局部項的三因子規則（e-prop 式的 eligibility） | 只學接線在脈衝化之後還成立嗎？估計的突觸運算能耗是多少？ |

在階段 1–3 中，Transformer 其餘部分（attention、下投影）仍然是用反向傳播訓練的一般 ANN，所以是**混合式**模型。階段 3 掃描時間步數 T；階段 4 把**整個 Transformer 都脈衝化**（包括 attention）。

### 相關工作（2026-11-30 搜尋）

- **脈衝語言模型：** SpikeGPT（2023，enwik8，46M）、SpikeLM（ICML 2024）、SpikeLLM（ICLR 2025）、SpikingLM（ICML 2026）、BiSpikCLM（2026）。它們都是用代理梯度反向傳播或蒸餾來學**權重**，沒有一個學**連接**。
- **SNN 的局部／結構可塑性：** DEEP R（Bellec 2018）；e-prop（Bellec 2020，*Nat. Commun.*），帶 eligibility trace 和廣播學習訊號的三因子規則；獎勵調節 STDP（Frémaux & Gerstner）；2025 年結合 e-prop 與 DEEP R 換線的 GPU 框架；三因子學習綜述（*Patterns* 2025）。這些都是用在分類或控制任務，沒有用在語言模型上。
- **能耗指標：** 沿用 SpikeLM 等研究的做法，在 45 nm 製程下分別計算累加（AC，0.9 pJ）和乘加（MAC，4.6 pJ）運算的次數（Horowitz 2014）。

**空缺：** 我們沒有找到任何在語言模型中學習脈衝樹突神經元*接線*的工作，不論是用局部規則還是其他方法。

### 結果

**重點摘要：**
1. 在 ANN 中，沒有任何局部規則贏過固定接線。只有在適應度夠準（反向傳播）時，換線才有幫助。
2. 細胞體**脈衝化**（LIF）之後：
   - 學接線仍然勝過「在同一個稀疏圖上學實數權重」（2.444 對 2.463，n=5，p=0.030）；
   - **局部三因子規則**這時開始勝過固定接線（2.481 對 2.508，p=0.014），接近用反向傳播訓練的實數權重，但還差一點（p=0.061）。
3. 脈衝二值 FFN **完全不需要乘法**，估計 FFN 能耗只有稠密 ANN 的 **0.29 倍**，代價是約 0.15 bits/byte 的效能損失。
4. 在 T=1 到 16 的**每一個**時間步數下，接線優勢都存在（5/5）；時間步越多，兩者的損失都越低。
5. 在**完整脈衝化**的 Transformer 中，不用 softmax 的脈衝 attention（Spikformer 式）無法做因果語言建模；加上多尺度因果衰減後大致修好（見階段 4）。

### Stage 1

| 換線適應度 | 局部？ | bits/byte |
|---|---|---|
| 反向傳播梯度（第一部分） | 否 | 2.291 ± 0.008 |
| *不換線（固定接線）* | – | 2.334 ± 0.010 |
| 三因子：突觸前 × 局部導數 × 隨機廣播誤差 | 是 | 2.344 ± 0.015 |
| 三因子 + 較嚴格門檻 + 較長平均 | 是 | 2.346 ± 0.018 |
| 隨機換線 | – | 2.362 ± 0.017 |
| 獎勵調節 Hebbian（R-STDP） | 是 | 2.374 ± 0.013 |
| Hebbian（STDP） | 是 | 2.379 ± 0.009 |

### Stage 2

| 細胞體／學習方式 | bits/byte | 放電率 |
|---|---|---|
| ANN 細胞體（GELU），反向傳播換線（第一部分） | 2.291 ± 0.008 | – |
| LIF，代理梯度換線 | 2.444 ± 0.008 (n=5) | 0.24 |
| LIF，三因子局部換線 | 2.481 ± 0.013 (n=5) | 0.20 |
| LIF，固定二值接線 | 2.508 ± 0.013 (n=5) | 0.18 |
| LIF，固定稀疏接線 + 實數權重 | 2.463 ± 0.013 (n=5) | 0.20 |

### Energy (FFN only, per token, 45 nm)

| FFN variant | MACs / token | ACs / token | energy / token (nJ) | vs dense |
|---|---|---|---|---|
| Dense FFN, squared (H=d) | 65,536 | 0 | 301.5 | 1.00× |
| RigL / SET, real weights (H=2d, k=d/2) | 98,304 | 0 | 452.2 | 1.50× |
| Binary ±1 rewired, ANN soma (ours, Part I) | 65,536 | 32,768 | 331.0 | 1.10× |
| Sparse real weights, LIF soma (T=4, rate 0.20) | 32,768 | 53,439 | 198.8 | 0.66× |
| Binary ±1 rewired, LIF soma (T=4, rate 0.24) | 0 | 97,080 | 87.4 | 0.29× |

### Stage 3

| T | 學接線（代理梯度換線） | 學實數權重（固定稀疏圖） | 接線優勢 | 放電率（接線／權重） |
|---|---|---|---|---|
| 1 | 2.508 ± 0.039 (n=2) | 2.521 ± 0.025 (n=2) | +0.013 | 0.29 / 0.23 |
| 2 | 2.479 ± 0.025 (n=2) | 2.509 ± 0.017 (n=2) | +0.030 | 0.18 / 0.15 |
| 4 | 2.444 ± 0.008 (n=5) | 2.463 ± 0.013 (n=5) | +0.019 | 0.24 / 0.20 |
| 8 | 2.419 ± 0.009 (n=2) | 2.432 ± 0.012 (n=2) | +0.012 | 0.28 / 0.23 |
| 16 | 2.402 ± 0.011 (n=2) | 2.412 ± 0.012 (n=2) | +0.010 | 0.29 / 0.24 |

### Stage 4

| Attention | FFN 學習方式 | bits/byte | attention 輸出放電率 |
|---|---|---|---|
| 脈衝，單純因果加總 | 換線二值接線 | 3.450 ± 0.001 | 0.68 |
| 脈衝，單純因果加總 | 實數權重 | 3.459 ± 0.002 | 0.69 |
| 脈衝，單純因果加總 | 固定二值接線 | 3.469 ± 0.001 | 0.69 |
| 脈衝，多尺度衰減 | 換線二值接線 | 2.774 ± 0.009 | 0.56 |
| 脈衝，多尺度衰減 | 實數權重 | 2.793 ± 0.009 | 0.56 |
| 脈衝，多尺度衰減 | 固定二值接線 | 2.838 ± 0.006 | 0.57 |

### 能耗：整個 block（投影層 + FFN），45 nm

| model (projections + FFN, 2 layers) | MACs / token | ACs / token | energy / token (nJ) | vs ANN |
|---|---|---|---|---|
| ANN reference: real attention projections + dense FFN (H=d) | 196,608 | 0 | 904.4 | 1.00× |
| Fully spiking, decayed attention, rewired binary FFN | 0 | 412,709 | 371.4 | 0.41× |
| Fully spiking, decayed attention, fixed binary FFN | 0 | 381,590 | 343.4 | 0.38× |

**統計（Welch t 檢定；脈衝版 n=5，ANN 版 n=3）：**
| 比較 | p 值 |
|---|---|
| 脈衝：學接線 vs 學實數權重 | 0.030 |
| 脈衝：學接線 vs 固定接線 | <0.001 |
| 脈衝：三因子 vs 固定接線 | 0.014 |
| 脈衝：三因子 vs 學實數權重 | 0.061（權重較好） |
| ANN：三因子 vs 固定接線 | 0.43 |

#### 解讀

1. **換線有沒有用，取決於適應度的品質。** 每次換線都會擾動下游的下投影。在 ANN 裡，局部訊號（Hebbian、R-STDP、三因子）太吵，換線帶來的好處抵不過擾動的代價。純 Hebbian 甚至比隨機換線還差，因為它聚集的是*彼此相關*、但對預測冗餘的輸入。提高換線門檻並拉長平均時間，也沒有解決這個問題（2.346 ± 0.018, n=3）。
2. **脈衝化改變了結果。** 使用 LIF 神經元時，固定的隨機接線差很多（2.508），所以好的接線更有價值；LIF 的偽導數也比 GELU 的導數更適合當作局部的「突觸後」訊號。三因子規則只用到三樣東西：突觸前活動、神經元自己的偽導數，以及經過隨機投影的廣播誤差。它補回了「固定接線」和「代理梯度換線」之間約 40% 的差距。這是本專案第一個**不靠反向傳播決定換線**、卻真的有幫助的設定。
3. **在 SNN 中，接線勝過權重的現象比在 ANN 中更明顯。** 使用 LIF 細胞體、相同扇入時，1 bit 的換線突觸勝過 32 bit 的實數權重（p=0.030，n=5）；階段 3 也顯示，這個優勢的方向在每個 T 下都一樣。
4. **能耗。** 第一部分的 ANN 版本在能耗上沒有優勢（是稠密的 1.10 倍），因為下投影仍然對兩倍數量的神經元做乘加。脈衝版本的兩層 FFN 都只做累加，而且下投影只在有脈衝時才計算（放電率約 0.2），所以只有稠密的 0.29 倍。

#### 階段 3：時間步數（方向 B）

時間步越多，脈衝數就是越精細的編碼，所以從 T=1 到 T=16 每種設定都在進步（學接線：2.508 → 2.402）。**接線優勢**（學實數權重的損失減去換線二值的損失）在每個 T 都是正的：+0.013、+0.030、+0.019、+0.012、+0.010。單看每個 T，只有 T=4（n=5）達到顯著，其他都只有 n=2；但五個獨立的 T 全部同號，符號檢定 p=0.03（單尾，5/5）。這個優勢沒有隨 T 變大，在 T 很大時反而略為縮小：脈衝越來越接近用放電率編碼的實數，情況又回到 ANN，而在 ANN 裡接線和權重的差距本來就比較小。換線模型的放電率比較高（T≥8 時約 0.28–0.29，權重版約 0.23–0.24），能耗因此略高。

#### 階段 4：完整脈衝化的 Transformer（方向 C）

這裡**每一層**收到的都是三值脈衝，包括 attention 區塊（q、k、v、輸出）和樹突 FFN 的輸入。Attention 不用 softmax（Spikformer 式，加上因果遮罩）；殘差流保持實數，接收 T 步的平均。

**單純的脈衝 attention 失敗了。** 用單純的因果加總 A·V 時，三種 FFN 設定都卡在約 3.45–3.47 bits/byte。這介於同一份資料上 bigram（3.89）和 trigram（3.11）計數模型之間，表示模型只用到前面一兩個位元組。診斷實驗（seed 0）：

| 設定（未註明者為 2000 步） | bits/byte |
|---|---|
| 脈衝 attention，單純因果加總 | 3.516 |
| ＋ 改用因果平均（1000 步） | 3.704（更差） |
| **實數 softmax attention**，FFN 輸入仍是脈衝（消融實驗） | **2.751** |
| 脈衝 attention 加上**多尺度因果衰減** γ_h^(i−j)，γ_h = 1 − 2^−h | 2.959 |

所以瓶頸在脈衝 attention，不在脈衝樹突 FFN。沒有 softmax 時，過去每個位置的權重都一樣，模型無法特別注意最近的上下文。每個 head 加上指數衰減（類似 RetNet，以及 SpikeGPT 使用的 RWKV 核心）就能恢復「近的比較重要」的偏好。這個衰減可以實作成會漏電的遞迴狀態，和 LIF 膜電位的漏電是同一種運算。

**加上衰減後的結果（4000 步）：**
- 換線二值 FFN：2.774 ± 0.009 (n=3)；
- 實數權重：2.793 ± 0.009 (n=3)；
- 固定二值接線：2.838 ± 0.006 (n=3)。

換線 vs 固定接線：p=0.001。換線 vs 實數權重：p=0.058。排序和第一、二部分相同（換線 < 實數權重 < 固定接線）。n=3 時，換線 vs 固定接線顯著，換線 vs 實數權重（差 0.020 bits/byte）邊緣顯著。完整脈衝化相對第一部分的 ANN（2.291）約損失 0.48 bits/byte，混合式模型則是 0.15。

**能耗。** 計入兩個 block 的投影層和 FFN（不含 attention 分數、embedding 和輸出層），完整脈衝模型完全不需要乘加運算，估計能耗是實數參考模型的 0.41 倍（見上表）。兩種模型的 attention 分數成本都隨上下文長度增加；在脈衝模型中它是三值、只做累加，唯一的乘法是衰減：每個狀態元素每一步乘一次，就像膜電位漏電。

#### 限制

- **混合式模型（階段 1–3）。** Attention、embedding 和下投影都是 ANN 元件，透過代理梯度用反向傳播訓練。只有 FFN 的第一層和細胞體是脈衝的，也只有*換線訊號*是局部的。
- 脈衝層採用直接（類比）輸入編碼，只測了一種模型尺寸，每個設定 2–5 個 seed。
- 能耗只估算 FFN，是從運算次數推算的（45 nm；AC 0.9 pJ，MAC 4.6 pJ），沒有計入記憶體存取和 attention。
- 脈衝模型比 ANN 差約 0.15 bits/byte，這是 SNN 常見的差距。縮小這個差距（例如更多時間步、可學習的門檻、SpikeLM 式的雙極脈衝）留待未來研究。
