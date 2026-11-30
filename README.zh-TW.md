[English](README.md) | **繁體中文**

# 只學接線、不學權重：脈衝樹突語言模型中的結構可塑性

*研究總覽 · 2026-12-01 · Chun-Yung Yong Lo*

> **一句話總結。** 在樹突脈衝神經網路中，學「每個突觸接到哪個輸入」（突觸固定為 ±1、沒有可訓練的權重），比在同一個稀疏圖上學實數權重更有效。而最適合語言模型的樹突神經元只有**一條長分支**，和經典容量理論的推薦正好相反。

這個研究的靈感來自 Roy & Basu (2015)：他們證明，使用二值突觸的脈衝神經元可以完全靠**長出和拆掉突觸**來學習，也就是大腦的「結構可塑性」。我們想知道，這種學習方式放進 Transformer 語言模型裡還行不行。

做法是把每個前饋層（FFN）的第一層換成樹突神經元：
- 每個神經元有 *m* 條非線性分支，分支的非線性是 b(z) = z² − 1；
- 每條分支有 *k* 個突觸，數值固定是 ±1；
- 這一層**只靠換線學習**：每隔一段時間，每個神經元拆掉自己最沒用的突觸，再從 16 個隨機候選輸入中接上最好的一個。

---

## 主要發現

### 1. 在脈衝網路中，學接線勝過學權重

![學接線 vs 學權重](figures/fig_wiring_vs_weights.png)

在 enwik8 上（2 層、d=128 的模型），我們比較同一個稀疏層的三種訓練方式：
- 換線的 ±1 接線；
- 在固定隨機圖上學實數權重（扇入相同）；
- 固定的 ±1 接線（不學習）。

| 模型 | 換線 ±1 接線 | 實數權重（固定圖） | 固定 ±1 接線 | 接線 vs 權重 |
|---|---|---|---|---|
| ANN（GELU 細胞體） | **2.291** | 2.316 | 2.334 | p=0.025（n=3） |
| 混合式 SNN（LIF 細胞體，FFN 脈衝化） | **2.444** | 2.463 | 2.508 | p=0.030（n=5） |
| 完整脈衝化 Transformer | **2.774** | 2.793 | 2.838 | p=0.058（n=3） |

*單位是 bits/byte，越低越好。* 在每一種設定下，1 bit 的換線突觸都勝過連接數相同的 32 bit 實數權重。固定的隨機接線永遠最差，所以真正重要的是*學出來的*接線。

### 2. 類似大腦的局部學習規則，在 SNN 中有用（在 ANN 中沒用）

上面的換線分數用的是反向傳播。我們也試了神經元自己就能算出來的局部規則：
- Hebbian（STDP 的對應版）；
- 獎勵調節 Hebbian（R-STDP 的對應版）；
- **三因子規則**：突觸前活動 × 神經元自己的導數 × 一個經過隨機投影、廣播給所有神經元的誤差訊號（random e-prop 的做法）。

結果：
- **ANN：** 沒有任何局部規則贏過固定接線（三因子 2.344，固定接線 2.334）。
- **混合式 SNN：** 三因子規則明顯勝過固定接線（2.481 對 2.508，p=0.014），補回了與「反向傳播換線」之間約 40% 的差距。

也就是說，脈衝神經元的偽導數提供了可用的局部學習訊號，而 ANN 的導數提供不了。

### 3. 不論時間步數多少，學接線都佔優勢

![時間步數](figures/fig_time_steps.png)

我們掃描 LIF 的時間步數 T = 1、2、4、8、16。步數越多，兩種模型的損失都越低（2.51 → 2.40），而學接線在五個 T 值下都勝過學權重（符號檢定 p=0.03）。這個優勢沒有隨 T 變大。

### 4. 完整脈衝化的 Transformer 需要「會衰減」的脈衝 attention

![Attention](figures/fig_attention.png)

當**每一層**（包括 attention）都改成接收脈衝時，常見的不用 softmax 的脈衝 attention（Spikformer 式）無法做因果語言建模。它卡在 3.45 bits/byte，介於 bigram（3.89）和 trigram（3.11）計數模型之間，表示它幾乎沒用到上下文。

消融實驗確認問題出在 attention，而不是脈衝樹突 FFN：attention 換回實數、FFN 輸入仍是脈衝時，2000 步就到 2.75，原版同樣步數只有 3.52。

修法是給每個 head 加上**多尺度因果衰減** γ^(i−j)（類似 RetNet，以及 SpikeGPT 使用的 RWKV 核心），讓近的位置權重比較大。這樣就修好了大部分：**3.45 → 2.77**。這個衰減可以實作成會漏電的狀態，和神經元膜電位的漏電是同一種運算。

### 5. 能耗：最低約為稠密 ANN 的 0.4 倍，但要付出準確度代價

![能耗](figures/fig_energy.png)

以 45 nm 製程的運算次數估計：乘加 4.6 pJ、累加 0.9 pJ。計入 attention 投影層和 FFN，不含 attention 分數和 embedding。

| 模型 | 能耗（相對稠密 ANN） | bits/byte |
|---|---|---|
| 稠密 ANN | 1.00× | 2.29 |
| ANN，換線 ±1 | 1.03× | 2.29 |
| 混合式 SNN | 0.76×（只看 FFN：0.29×） | 2.44 |
| **完整脈衝化** | **0.41×**，完全不需要乘法 | 2.77 |

ANN 版省的是記憶體（一個突觸只要存一個索引加一個符號位元），不省電。脈衝化才省電，但在這個小規模下，準確度約差 0.15 bits/byte（混合式）或 0.48 bits/byte（完整脈衝化）。

### 6. ANN 基準：只靠換線，就能追平動態稀疏訓練

在非線性、神經元數和突觸數都相同的條件下，換線的 ±1 突觸**追平了 RigL 和 SET**；這兩種方法每個突觸都要存一個 32 bit 權重。
- prose（3 個 seed）：2.115，RigL 是 2.115，SET 是 2.114；
- enwik8：2 層模型 2.291，RigL 是 2.291；4 層模型 1.906，RigL 是 1.898（p=0.28）。

兩者都勝過 edge-popup，也追平或勝過突觸數相同的稠密層。換線最好安排成**關鍵期**：訓練前期大量換線，後期固定。

### 7. 最好的樹突神經元只有一條長分支，和容量準則正好相反

![分支規律](figures/fig_branch_law.png)

Roy & Basu 用神經元的布林容量來決定分支數，這個準則會選 **m=16** 條分支、每條 4 個突觸。在語言模型裡，這在三個語料（prose、Python 程式碼、enwik8）上都是**最差**的選擇。

我們用 10 種設定把分支數、分支長度和突觸數拆開（圖 b）：
- **分支數量**決定損失（R² = 0.79）；
- 突觸數（R² = 0.18）和輸入兩兩交互作用的數量（R² = 0.11）都解釋不了；
- 只有一條 16 突觸分支的神經元，勝過容量準則推薦、有 64 個突觸的 16 分支神經元（2.127 對 2.181，p=0.024）。

**實用準則：** 每個樹突神經元只給一條長的非線性分支。

### 8. 分支多為什麼不好，仍是未解問題（檢驗了三個假說）

| 假說 | 檢驗方式 | 結果 |
|---|---|---|
| 長分支能把相關的輸入聚在一起 | 對輸入做白化，消除所有相關性 | ✗ 約 3/4 的效應仍然存在 |
| 長分支能覆蓋更多輸入兩兩之間的交互作用 | 配對覆蓋數相同、突觸數相差 2–4 倍 | ✗ 覆蓋數預測不了損失 |
| 平均很多條分支會讓細胞體輸入變得接近常態分布，神經元失去選擇性 | (i) 量測峰度；(ii) 改用取最大值來保留重尾 | (i) ✓ 峰度約為 1/m；(ii) ✗ 沒有改善 |

被否證的假說，我們都如實回報為負面結果。

---

## 限制

- **規模小。** 2–4 層、d=128–256，資料是 100 萬字元的 prose 和 1 億位元組的 enwik8，在筆電（Apple M3）上完成。這些效應在 SpikeGPT、SpikeLM 這種規模的脈衝語言模型上是否成立，尚未驗證。
- 每個設定 2–5 個 seed；部分 p 值（約 0.05–0.06）只是邊緣顯著。
- 能耗是用運算次數估計的，不是在神經形態晶片上實測，也沒有計入記憶體存取和 attention 分數的成本。
- 混合式 SNN 中，attention 和下投影是一般的網路層，用代理梯度透過反向傳播訓練。

## 詳細報告

| 部分 | 內容 | English | 中文 |
|---|---|---|---|
| 一 | ANN：方法、基線（RigL / SET / edge-popup）、放大規模、關鍵期、容量準則反轉 | [docs/PART1.md](docs/PART1.md) | [docs/PART1.zh-TW.md](docs/PART1.zh-TW.md) |
| 二 | SNN：局部學習規則、LIF 細胞體、時間步數掃描、完整脈衝化 Transformer、能耗 | [snn/README.md](snn/README.md) | [snn/README.md#繁體中文](snn/README.md#繁體中文) |
| 三 | 樹突分支該多長？可聚集度、白化、配對覆蓋數、峰度 | [theory/README.md](theory/README.md) | [theory/README.md#繁體中文](theory/README.md#繁體中文) |

## 重現方式

```bash
python -m venv .venv && .venv/bin/pip install torch numpy matplotlib
.venv/bin/python runner.py <config.json> 1          # 例如 snn/e11_spiking.json、snn/e17_fullsnn_decay.json、theory/e18_pairs.json
.venv/bin/python figures/make_overview_figs.py      # 從 results/*.json 產生上面的圖
.venv/bin/python build_readme.py && .venv/bin/python snn/build.py && .venv/bin/python theory/build.py   # 產生詳細報告
```

這份 README 的所有數字都來自 `results/*.json`。模型在 `dsp.py`，每個實驗都是一個由 `runner.py` 執行的 JSON 設定檔。

## 主要參考文獻

Roy & Basu, *An online unsupervised structural plasticity algorithm for spiking neural networks*, IEEE TNNLS 2017（arXiv:1512.01314）· Poirazi & Mel (2001) · Bellec et al. (2018) DEEP R；(2020) e-prop · Evci et al. (2020) RigL · Mocanu et al. (2018) SET · Ramanujan et al. (2020) edge-popup · Zhou et al. (2023) Spikformer · Zhu et al. (2023) SpikeGPT · Xing et al. (2024) SpikeLM · Sun et al. (2023) RetNet · Horowitz (2014)。
