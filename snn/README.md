# Part II · Toward a spiking, locally-learned version / 第二部分：邁向脈衝化與局部學習

*Work in progress · started 2026-11-30*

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

## Status

- [x] Local fitness rules implemented (`fitness=` `efb` / `hebb` / `rhebb` / `random` in `dsp.py`)
- [x] LIF spiking soma implemented (`spiking={"T":4,"lam":0.9}`), with smoke tests passing (firing rate ≈ 20%)
- [ ] Stage 1 on enwik8 S, 3 seeds (`snn/e10_local.json`): running
- [ ] Stage 2 on enwik8 S, 3 seeds, plus energy estimate

Results will be added here and summarised in the main README.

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

### 進度

- [x] 局部適應度規則（`dsp.py` 的 `fitness=` `efb` / `hebb` / `rhebb` / `random`）
- [x] LIF 脈衝細胞體（`spiking={"T":4,"lam":0.9}`），冒煙測試通過，放電率約 20%
- [ ] 階段 1：enwik8 小模型，3 個 seed（`snn/e10_local.json`），執行中
- [ ] 階段 2：enwik8 小模型，3 個 seed，加上能耗估計
