# Part II · Toward a spiking, locally-learned version / 第二部分：邁向脈衝化與局部學習

*Technical report, Part II · 2026-11-30 · enwik8, 2-layer d=128 model, 3 seeds per setting*

**English** · [繁體中文](#繁體中文)

## Why

Part I (the [main README](../README.md)) is an **ANN**. Its neurons output real numbers, and the rewiring fitness is the **backpropagated** gradient of a virtual weight. Roy & Basu (2015) instead used **spiking** neurons with an **unsupervised, local** STDP-based fitness. Part II closes this gap in two stages:

| Stage | What changes | Question |
|---|---|---|
| **1. Local fitness** (ANN) | The rewiring score no longer uses backprop. Candidates: two-factor Hebbian (pre × post covariance, the STDP analogue), reward-modulated Hebbian (R-STDP analogue), a **three-factor rule**: pre × local post-derivative × a *fixed random projection of the output error* broadcast to all neurons (the random e-prop / DFA idea), and random rewiring as a control | Can the wiring be learned with a local rule, and how much does it cost relative to backprop? |
| **2. Spiking dendritic FFN** | The soma becomes a leaky integrate-and-fire neuron (T=4 steps, soft reset, fast-sigmoid surrogate gradient); the FFN output is spikes. Fitness: surrogate gradient or the three-factor rule with the LIF pseudo-derivative (e-prop-style eligibility) | Does wiring-only learning survive spiking, and what is the estimated synaptic-operation energy? |

The rest of the Transformer (attention, down-projection) is still a conventional ANN trained by backprop, so this is a **hybrid** model. A fully spiking language model is out of scope on a laptop.

## Related work (search, 2026-11-30)

- **Spiking LMs:** SpikeGPT (Zhu et al. 2023; enwik8, 46M), SpikeLM (Xing et al., ICML 2024), SpikeLLM (Xing et al., ICLR 2025), SpikingLM (Liang et al., ICML 2026), BiSpikCLM (2026). All of them learn **weights** by surrogate-gradient backprop or distillation; none learns **connectivity**.
- **Local / structural plasticity in SNNs:** DEEP R (Bellec et al. 2018); e-prop (Bellec et al. 2020, *Nat. Commun.*), a three-factor rule with eligibility traces and broadcast learning signals; reward-modulated STDP (Frémaux & Gerstner 2010, 2016); a GPU framework for e-prop with DEEP R rewiring (2025); the three-factor learning survey (Mazurek et al., *Patterns* 2025). These are evaluated on classification or control, not on language modelling.
- **Energy metric:** following SpikeLM and others, we count accumulate (AC, 0.9 pJ) vs multiply-accumulate (MAC, 4.6 pJ) operations at 45 nm (Horowitz 2014).

**Gap:** we found no work that learns the *wiring* of spiking dendritic neurons in a language model, either with a local rule or with any other.

## Results

**TL;DR.** (1) In the ANN, no local rule beats fixed wiring: rewiring only helps when the fitness is accurate (backprop). (2) After **spiking** the soma (LIF), learning the wiring still clearly beats learning real weights on the same sparse graph (2.449 vs 2.472, p=0.004), and the **local three-factor rule** now improves on fixed wiring (2.487 vs 2.516, p=0.051) and is statistically indistinguishable from real weights trained by backprop (p=0.20). (3) The spiking binary FFN needs **no multiplications** and an estimated **0.29×** the FFN energy of a dense ANN, at a cost of about 0.16 bits/byte.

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
| LIF, rewiring by surrogate gradient | 2.449 ± 0.005 | 0.24 |
| LIF, rewiring by three-factor rule (local) | 2.487 ± 0.014 | 0.20 |
| LIF, fixed binary wiring | 2.516 ± 0.007 | 0.18 |
| LIF, fixed sparse wiring + real weights | 2.472 ± 0.003 | 0.19 |

### Energy (FFN only, per token, 45 nm)

| FFN variant | MACs / token | ACs / token | energy / token (nJ) | vs dense |
|---|---|---|---|---|
| Dense FFN, squared (H=d) | 65,536 | 0 | 301.5 | 1.00× |
| RigL / SET, real weights (H=2d, k=d/2) | 98,304 | 0 | 452.2 | 1.50× |
| Binary ±1 rewired, ANN soma (ours, Part I) | 65,536 | 32,768 | 331.0 | 1.10× |
| Sparse real weights, LIF soma (T=4, rate 0.19) | 32,768 | 52,078 | 197.6 | 0.66× |
| Binary ±1 rewired, LIF soma (T=4, rate 0.24) | 0 | 96,959 | 87.3 | 0.29× |

**Statistics (Welch t-tests, n=3 each).** Spiking, wiring vs real weights: p=0.004; spiking, wiring vs fixed: p=0.0003; spiking, three-factor vs fixed: p=0.051; spiking, three-factor vs real weights: p=0.20; ANN, three-factor vs fixed: p=0.43.

### Interpretation

1. **Fitness quality decides whether rewiring helps.** Each swap perturbs the downstream down-projection. In the ANN, the noisy local signals (Hebbian, R-STDP, three-factor) produce swaps whose benefit does not cover that cost. Pure Hebbian is even worse than random, because it clusters *correlated* inputs that are redundant rather than predictive. A stricter swap margin with longer averaging did not fix this (2.346 ± 0.018, n=3).
2. **Spiking changes the picture.** With LIF neurons, fixed random wiring is much worse (2.516), so a good wiring is worth more. The LIF pseudo-derivative also makes a sharper local "post" term than the GELU derivative. The three-factor rule, which uses only presynaptic activity, the neuron's own pseudo-derivative and a broadcast, randomly projected error, recovers about 40% of the gap between fixed wiring and surrogate-gradient rewiring. This is the first configuration in this project where **rewiring without backprop** helps.
3. **Wiring beats weights more clearly in SNNs** than in ANNs: with LIF somas, 1-bit rewired synapses beat 32-bit real weights on the same fan-in (p=0.004).
4. **Energy.** The ANN version of Part I has no energy advantage (1.10× dense), because its down-projection still uses MACs over 2× more neurons. In the spiking version both FFN layers are accumulate-only, and the down-projection is only touched by spikes (rate about 0.2), which gives 0.29× dense.

### Limitations

- **Hybrid model.** Attention, embeddings and the down-projection are ANN components trained by backprop through surrogate gradients. Only the FFN's first layer and soma are spiking, and only the *rewiring* signal is local.
- Direct (analog) input coding into the spiking layer, T=4, one model size, 3 seeds.
- Energy is estimated from operation counts (45 nm; AC 0.9 pJ, MAC 4.6 pJ) for the FFN only. Memory access and the attention block are not included.
- The spiking model loses about 0.16 bits/byte compared with the ANN, a typical SNN gap. Closing it (more time steps, learnable thresholds, bipolar spikes as in SpikeLM) is future work.

### Reproduce

```bash
.venv/bin/python runner.py snn/e10_local.json 1      # stage 1 (local rules, ANN)
.venv/bin/python runner.py snn/e11_spiking.json 1    # stage 2 (LIF)
.venv/bin/python runner.py snn/e12_efb_tuned.json 1  # stricter margin + longer averaging
.venv/bin/python snn/build.py                        # regenerates this README from results/*.json
```

---

## 繁體中文

### 為什麼要做第二部分

第一部分（[主 README](../README.zh-TW.md)）是 **ANN**：神經元輸出實數，換線的適應度用的是**反向傳播**的梯度。Roy & Basu (2015) 原本的設計則是**脈衝**神經元，搭配**非監督、局部**的 STDP 適應度。第二部分分兩個階段縮小這個差距：

| 階段 | 改變了什麼 | 要回答的問題 |
|---|---|---|
| **1. 局部適應度**（ANN） | 換線分數不再用反向傳播。候選規則有四種：兩因子 Hebbian（突觸前 × 突觸後共變，STDP 的對應版）；獎勵調節 Hebbian（R-STDP 的對應版）；**三因子規則**（突觸前 × 局部突觸後導數 × 一個*固定隨機投影*的輸出誤差廣播訊號，也就是 random e-prop／DFA 的想法）；以及隨機換線作為對照 | 接線能不能只靠局部規則學會？和反向傳播相比差多少？ |
| **2. 脈衝樹突 FFN** | 細胞體改成漏電積分放電（LIF）神經元：T=4 步、軟重置、fast-sigmoid 代理梯度，FFN 的輸出變成脈衝。適應度用代理梯度，或用以 LIF 偽導數為局部項的三因子規則（e-prop 式的 eligibility） | 只學接線在脈衝化之後還成立嗎？估計的突觸運算能耗是多少？ |

Transformer 其餘部分（attention、下投影）仍然是用反向傳播訓練的一般 ANN，所以這是**混合式**模型。完整的脈衝語言模型超出筆電的能力範圍。

### 相關工作（2026-11-30 搜尋）

- **脈衝語言模型：** SpikeGPT（2023，enwik8，46M）、SpikeLM（ICML 2024）、SpikeLLM（ICLR 2025）、SpikingLM（ICML 2026）、BiSpikCLM（2026）。它們都是用代理梯度反向傳播或蒸餾來學**權重**，沒有一個學**連接**。
- **SNN 的局部／結構可塑性：** DEEP R（Bellec 2018）；e-prop（Bellec 2020，*Nat. Commun.*），帶 eligibility trace 和廣播學習訊號的三因子規則；獎勵調節 STDP（Frémaux & Gerstner）；2025 年結合 e-prop 與 DEEP R 換線的 GPU 框架；三因子學習綜述（*Patterns* 2025）。這些都是用在分類或控制任務，沒有用在語言模型上。
- **能耗指標：** 沿用 SpikeLM 等研究的做法，在 45 nm 製程下分別計算累加（AC，0.9 pJ）和乘加（MAC，4.6 pJ）運算的次數（Horowitz 2014）。

**空缺：** 我們沒有找到任何在語言模型中學習脈衝樹突神經元*接線*的工作，不論是用局部規則還是其他方法。

### 結果

**重點摘要：**
1. 在 ANN 中，沒有任何局部規則贏過固定接線。只有在適應度夠準（反向傳播）時，換線才有幫助。
2. 細胞體**脈衝化**（LIF）之後：
   - 學接線仍然明顯勝過「在同一個稀疏圖上學實數權重」（2.449 對 2.472，p=0.004）；
   - **局部三因子規則**這時開始勝過固定接線（2.487 對 2.516，p=0.051），並且和用反向傳播訓練的實數權重在統計上無法區分（p=0.20）。
3. 脈衝二值 FFN **完全不需要乘法**，估計 FFN 能耗只有稠密 ANN 的 **0.29 倍**，代價是約 0.16 bits/byte 的效能損失。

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
| LIF，代理梯度換線 | 2.449 ± 0.005 | 0.24 |
| LIF，三因子局部換線 | 2.487 ± 0.014 | 0.20 |
| LIF，固定二值接線 | 2.516 ± 0.007 | 0.18 |
| LIF，固定稀疏接線 + 實數權重 | 2.472 ± 0.003 | 0.19 |

### Energy (FFN only, per token, 45 nm)

| FFN variant | MACs / token | ACs / token | energy / token (nJ) | vs dense |
|---|---|---|---|---|
| Dense FFN, squared (H=d) | 65,536 | 0 | 301.5 | 1.00× |
| RigL / SET, real weights (H=2d, k=d/2) | 98,304 | 0 | 452.2 | 1.50× |
| Binary ±1 rewired, ANN soma (ours, Part I) | 65,536 | 32,768 | 331.0 | 1.10× |
| Sparse real weights, LIF soma (T=4, rate 0.19) | 32,768 | 52,078 | 197.6 | 0.66× |
| Binary ±1 rewired, LIF soma (T=4, rate 0.24) | 0 | 96,959 | 87.3 | 0.29× |

**統計（Welch t 檢定，各 n=3）：**
| 比較 | p 值 |
|---|---|
| 脈衝：學接線 vs 學實數權重 | 0.004 |
| 脈衝：學接線 vs 固定接線 | 0.0003 |
| 脈衝：三因子 vs 固定接線 | 0.051 |
| 脈衝：三因子 vs 學實數權重 | 0.20 |
| ANN：三因子 vs 固定接線 | 0.43 |

#### 解讀

1. **換線有沒有用，取決於適應度的品質。** 每次換線都會擾動下游的下投影。在 ANN 裡，局部訊號（Hebbian、R-STDP、三因子）太吵，換線帶來的好處抵不過擾動的代價。純 Hebbian 甚至比隨機換線還差，因為它聚集的是*彼此相關*、但對預測冗餘的輸入。提高換線門檻並拉長平均時間，也沒有解決這個問題（2.346 ± 0.018, n=3）。
2. **脈衝化改變了結果。** 使用 LIF 神經元時，固定的隨機接線差很多（2.516），所以好的接線更有價值；LIF 的偽導數也比 GELU 的導數更適合當作局部的「突觸後」訊號。三因子規則只用到三樣東西：突觸前活動、神經元自己的偽導數，以及經過隨機投影的廣播誤差。它補回了「固定接線」和「代理梯度換線」之間約 40% 的差距。這是本專案第一個**不靠反向傳播決定換線**、卻真的有幫助的設定。
3. **在 SNN 中，接線勝過權重的現象比在 ANN 中更明顯。** 使用 LIF 細胞體、相同扇入時，1 bit 的換線突觸勝過 32 bit 的實數權重（p=0.004）。
4. **能耗。** 第一部分的 ANN 版本在能耗上沒有優勢（是稠密的 1.10 倍），因為下投影仍然對兩倍數量的神經元做乘加。脈衝版本的兩層 FFN 都只做累加，而且下投影只在有脈衝時才計算（放電率約 0.2），所以只有稠密的 0.29 倍。

#### 限制

- **混合式模型。** Attention、embedding 和下投影都是 ANN 元件，透過代理梯度用反向傳播訓練。只有 FFN 的第一層和細胞體是脈衝的，也只有*換線訊號*是局部的。
- 脈衝層採用直接（類比）輸入編碼，T=4，只測了一種模型尺寸，每個設定 3 個 seed。
- 能耗只估算 FFN，是從運算次數推算的（45 nm；AC 0.9 pJ，MAC 4.6 pJ），沒有計入記憶體存取和 attention。
- 脈衝模型比 ANN 差約 0.16 bits/byte，這是 SNN 常見的差距。縮小這個差距（例如更多時間步、可學習的門檻、SpikeLM 式的雙極脈衝）留待未來研究。
