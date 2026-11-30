# Part III · How long should a dendritic branch be? / 第三部分：樹突分支該多長？

*Technical report, Part III · 2026-12-01 (R5–R6 added the same day) · 2-layer d=128 model, H=256 neurons, s=64 binary synapses per neuron, 3 corpora*

**English** · [繁體中文](#繁體中文)

## Question

Every neuron has a fixed budget of s = m·k = 64 synapses, split into m branches of k synapses each. Roy & Basu (2015) choose m by maximising the Poirazi–Mel capacity B_N(m), the number of Boolean functions the neuron can realise. For our sizes that rule picks **m=16** (16 branches of 4 synapses). Part I (§5.3 of the [Part I report](../docs/PART1.md)) found the opposite on one corpus. Part III asks three things:

1. Does the reversal hold across corpora?
2. Can a data-driven criterion, computed *before* training any dendritic model, predict the best m?
3. If it can, is its explanation the right one?

## A data criterion: clusterability

With squared branches b(z) = z² − 1 and standardised inputs, a branch with k signed synapses s has expected output E[b] = (k − 1)·ρ̄, where ρ̄ is the mean signed pairwise correlation among its inputs. Given the budget, the best achievable per-branch signal is therefore

  **B(k) = (k − 1)·ρ\*(k)**,

where ρ\*(k) is the best mean correlation achievable among k inputs: a *clusterability curve* of the FFN-input correlation matrix. We estimate it greedily (signed cluster growth from every seed input) on the FFN inputs of a **dense reference model** trained on each corpus (`theory/clusterability.py`). The criterion makes two predictions:

- **P1 (ranking):** loss over m follows B(64/m).
- **P2 (magnitude):** the corpus with the largest B advantage of long over short branches shows the largest loss gap between m=16 and m=1.

## Results

Final validation bits/byte after 4000 steps (mean ± sd, number of seeds in brackets). Best m per corpus in bold. Rows in italics are the two criteria; for both, higher means "predicted better".

| Corpus | m=1 (1×64) | m=2 (2×32) | m=4 (4×16) | m=8 (8×8) | m=16 (16×4) | dense FFN |
|---|---|---|---|---|---|---|
| prose | **2.115 ± 0.006 (3)** | 2.126 ± 0.002 (2) | 2.132 ± 0.004 (2) | 2.148 (1) | 2.181 ± 0.003 (2) | 2.102 (1) |
| code | **2.026 ± 0.008 (2)** | 2.030 ± 0.006 (2) | 2.041 ± 0.010 (2) | 2.053 ± 0.012 (2) | 2.074 ± 0.008 (2) | 2.015 (1) |
| enwik8 | **2.291 ± 0.008 (3)** | 2.292 ± 0.015 (2) | 2.309 ± 0.009 (2) | 2.351 ± 0.004 (2) | 2.367 ± 0.006 (2) | 2.299 (1) |
| prose, ZCA-whitened | 2.198 ± 0.009 (2) | – | 2.225 ± 0.007 (2) | – | 2.247 ± 0.002 (2) | – |
| *Poirazi–Mel capacity B_N (bits)* | *172* | *222* | *272* | *313* | *331* | |
| *clusterability B(64/m), prose* | *7.08* | *5.53* | *3.51* | *1.90* | *0.89* | |
| *clusterability B(64/m), code* | *11.43* | *8.16* | *4.87* | *2.50* | *1.08* | |
| *clusterability B(64/m), enwik8* | *6.96* | *5.44* | *3.49* | *1.89* | *0.89* | |

**R1. The reversal is general.** On all three corpora the loss rises steadily as branches get shorter, and m=1–2 is best. The m=1 vs m=16 gap is 0.066 (prose, p=0.001), 0.047 (code, p=0.027) and 0.077 (enwik8, p=0.001) bits/byte. m=1 and m=2 are statistically tied on code and enwik8. The capacity rule B_N, which ranks m=16 best, gets the order exactly backwards on every corpus.

**R2. Clusterability predicts the ranking (P1 ✓), but the test is weak.** B(k) increases with k on every corpus, so it always predicts "longest branch is best". That matches R1, but any criterion that rewards long branches would.

**R3. The magnitude prediction fails (P2 ✗).** Code has by far the most clusterable inputs (B(64) = 11.4, against 7.1 for prose and 7.0 for enwik8), yet it shows the *smallest* gap (0.047, against 0.066 and 0.077).

**R4. Whitening falsifies clusterability as the explanation.** We ZCA-whiten the FFN input online (running mean and covariance, inverse square root recomputed every 25 steps). That sets all input correlations to zero, so B(k) ≈ 0 for every k and clusterability predicts *no* preference between m. In fact the long-branch advantage survives: m=16 − m=1 = 0.049 bits/byte (74% of the unwhitened gap; p=0.07, n=2). Whitening also hurts every m by about 0.07–0.09 bits/byte.

## Interpretation

- **Practical rule:** with squared dendritic branches in a language model, use **a few long branches** (m=1–2). Do not use the Boolean capacity B_N to choose m.
- **Hypothesis 1, clustering, falsified.** Clustering correlated inputs onto a branch does happen (the alignment statistic in Part I §5.4), but R3 and R4 show it is *not* the main reason long branches win.
- **Hypothesis 2, interaction coverage, tested and falsified (R5 below).** A squared branch computes z² = Σᵢ xᵢ² + 2 Σ_{i<j} sᵢsⱼ xᵢxⱼ, so a neuron covers m·k(k−1)/2 input pairs (2016 … 96 for m = 1 … 16 at s=64). That account is data-independent and fits R1–R4, so we tested it directly.
- **Negative result, reported as such:** the clusterability criterion was designed in advance as this project's theoretical contribution. It passes the weak test (P1) and fails the two strong ones (P2, whitening).

## R5. Decoupling branch count, branch length, pair coverage and synapse count

We added five (m, k) configurations off the s=64 line, chosen so that pairs of configurations have **matched pair coverage but 2–4× different synapse counts** (prose, 2 seeds each; † = new).

| m | k | pairs m·k(k−1)/2 | synapses m·k | bits/char (seeds) |
|---|---|---|---|---|
| 16 | 4 | 96 | 64 | 2.181 ± 0.003 (2) |
| 1 | 16 | 120 | 16 | 2.127 ± 0.007 (2) † |
| 8 | 8 | 224 | 64 | 2.148 (1) |
| 2 | 16 | 240 | 32 | 2.132 ± 0.005 (2) † |
| 4 | 16 | 480 | 64 | 2.132 ± 0.004 (2) |
| 1 | 32 | 496 | 32 | 2.119 ± 0.004 (2) † |
| 2 | 32 | 992 | 64 | 2.126 ± 0.002 (2) |
| 16 | 16 | 1920 | 256 | 2.171 ± 0.024 (2) † |
| 4 | 32 | 1984 | 128 | 2.120 ± 0.001 (2) † |
| 1 | 64 | 2016 | 64 | 2.115 ± 0.006 (3) |

- **Pair coverage does not explain the loss.** At matched coverage the results differ strongly. m=1, k=16 (16 synapses, 120 pairs) reaches **2.127**, far better than m=16, k=4 (64 synapses, 96 pairs; 2.181; p=0.024). m=16, k=16 (256 synapses, 1920 pairs) reaches 2.171, much worse than m=1, k=64 (64 synapses, 2016 pairs; 2.115; p=0.174, n=2 vs 3).
- **Synapse count does not explain it either.** Neurons with 4× *more* synapses can be worse.
- **The number of branches m does.** Single-predictor fits to the 10 configurations: R² = 0.79 for log m, 0.67 for log k, 0.18 for log synapses and 0.11 for log pairs (m and k together: 0.86). At fixed m, longer branches help only a little (m=1: 16 → 64 synapses gains about 0.012). Adding branches costs a lot, whatever their length.

**Revised conclusion.** What hurts is having **many branches whose outputs are averaged** at the soma, not having short branches or few synapses. The practical rule gets sharper: a dendritic neuron in this LM should have one (or very few) long nonlinear branch. A single 16-synapse branch beats the 64-synapse, 16-branch design that the capacity criterion recommends.

## R6. Testing the averaging mechanism

**Hypothesis.** A squared branch output z²−1 is heavy-tailed (shifted χ²₁, excess kurtosis 12 for Gaussian z), so a single-branch neuron is *selective*. Averaging m nearly independent branches drives the soma input toward a Gaussian (central limit theorem), and the learnable gain can rescale it but not restore its shape. Two predictions were stated before measuring.

**(i) Soma-input kurtosis falls as about 1/m: confirmed.** Measured on the saved prose models (rewired; median over neurons, mean over layers and seeds; `theory/kurtosis.py`):

| m | branch kurtosis | soma-input kurtosis | branch ÷ m | branch correlation | loss (bits/char) |
|---|---|---|---|---|---|
| 1 | 10.4 | **10.39** | 10.39 | – | 2.115 |
| 4 | 9.1 | **3.42** | 2.28 | 0.034 | 2.132 |
| 8 | 8.9 | **1.69** | 1.11 | 0.016 | 2.148 |
| 16 | 8.8 | **0.87** | 0.55 | 0.008 | 2.181 |

Each branch stays heavy-tailed (kurtosis ≈ 9), branches within a neuron are almost uncorrelated, and the soma input loses its tail roughly as 1/m (slightly slower, because of the small positive correlation). Loss rises in the same order.

**(ii) Restoring the tail removes the penalty: falsified.** We replaced the mean over branches by a **max** (`pool: "max"`). For independent χ²₁ branches this keeps far more of the tail (simulated excess kurtosis at m=16: 3.3 for max vs 0.74 for mean). The penalty does not shrink: m=4: max 2.143 vs mean 2.132 (p=0.31); m=16: max 2.190 vs mean 2.181 (p=0.11). Max pooling is, if anything, slightly worse, and m=16 with max stays far behind m=1 (2.115).

**Conclusion of R5–R6.** The empirical law is robust: **loss grows with the number of branches, not with synapse count or pair coverage, and many-branch neurons have Gaussianised soma inputs.** But restoring a heavy tail by max-pooling does not help, so the loss of kurtosis is a correlate, not a sufficient cause. A confound remains: with max pooling, the gradient and therefore the rewiring fitness reach only the winning branch, so the other branches rewire much more slowly. The mechanism behind the branch-count penalty is still open. We report the law, the confirmed prediction and the falsified one.

## Limitations

Two seeds for the new runs (three for prose m=1 and enwik8 m=1). One model size. The dense reference for B(k) is a single seed. The greedy estimate of ρ\*(k) is a lower bound. Whitening, R5 and R6 were tested on prose only.

## Reproduce

```bash
.venv/bin/python runner.py theory/e13_msweep.json 1   # dense references + m-sweep on code / enwik8 / prose
.venv/bin/python theory/clusterability.py             # B(k) from the dense references -> results/clusterability.json
.venv/bin/python runner.py theory/e16_whiten.json 1   # whitening falsification test
.venv/bin/python runner.py theory/e18_pairs.json 1    # R5: matched pair coverage, different synapse counts
.venv/bin/python theory/kurtosis.py                   # R6 (i): soma-input kurtosis of the saved m-sweep models
.venv/bin/python runner.py theory/e19_maxpool.json 1  # R6 (ii): max instead of mean over branches
.venv/bin/python theory/build.py                      # regenerates this README
```

---

## 繁體中文

### 問題

每個神經元有固定的突觸預算 s = m·k = 64，分成 m 條分支，每條 k 個突觸。Roy & Basu (2015) 用 Poirazi–Mel 容量 B_N(m)（神經元能實現的布林函數數量）來選 m。在我們的尺寸下，這個準則會選 **m=16**（16 條分支、每條 4 個突觸）。第一部分（[第一部分報告](../docs/PART1.zh-TW.md) §5.3）在一個語料上發現結果正好相反。第三部分要回答三件事：

1. 這個「反轉」在不同語料上都成立嗎？
2. 有沒有一個用資料算的準則，能在*訓練任何樹突模型之前*就預測最佳的 m？
3. 如果能預測，它背後的解釋對不對？

### 資料準則：可聚集度（clusterability）

分支用平方非線性 b(z) = z² − 1，輸入經過標準化。一條有 k 個帶正負號突觸的分支，期望輸出是 E[b] = (k − 1)·ρ̄，其中 ρ̄ 是分支內輸入兩兩之間（帶號）相關係數的平均。在固定預算下，每條分支能達到的最佳訊號是

  **B(k) = (k − 1)·ρ\*(k)**，

其中 ρ\*(k) 是在 k 個輸入中能找到的最大平均相關，也就是 FFN 輸入相關矩陣的「可聚集度曲線」。我們用貪婪法估計它（從每個輸入出發，逐步加入帶號的輸入擴大群集）。資料來源是在每個語料上訓練的**稠密參考模型**的 FFN 輸入（`theory/clusterability.py`）。這個準則做出兩個預測：

- **P1（排序）：** 不同 m 的損失排序會跟著 B(64/m) 走。
- **P2（幅度）：** 長分支相對短分支的 B 優勢最大的語料，m=16 和 m=1 之間的損失差距也應該最大。

### 結果

表中是訓練 4000 步後的驗證集 bits/byte（平均 ± 標準差，括號內是 seed 數）。每個語料最好的 m 以粗體標示。斜體列是兩個準則的數值，數值越高代表「預測越好」。

| 語料 | m=1 (1×64) | m=2 (2×32) | m=4 (4×16) | m=8 (8×8) | m=16 (16×4) | dense FFN |
|---|---|---|---|---|---|---|
| prose | **2.115 ± 0.006 (3)** | 2.126 ± 0.002 (2) | 2.132 ± 0.004 (2) | 2.148 (1) | 2.181 ± 0.003 (2) | 2.102 (1) |
| code | **2.026 ± 0.008 (2)** | 2.030 ± 0.006 (2) | 2.041 ± 0.010 (2) | 2.053 ± 0.012 (2) | 2.074 ± 0.008 (2) | 2.015 (1) |
| enwik8 | **2.291 ± 0.008 (3)** | 2.292 ± 0.015 (2) | 2.309 ± 0.009 (2) | 2.351 ± 0.004 (2) | 2.367 ± 0.006 (2) | 2.299 (1) |
| prose, ZCA-whitened | 2.198 ± 0.009 (2) | – | 2.225 ± 0.007 (2) | – | 2.247 ± 0.002 (2) | – |
| *Poirazi–Mel 容量 B_N（bits）* | *172* | *222* | *272* | *313* | *331* | |
| *clusterability B(64/m), prose* | *7.08* | *5.53* | *3.51* | *1.90* | *0.89* | |
| *clusterability B(64/m), code* | *11.43* | *8.16* | *4.87* | *2.50* | *1.08* | |
| *clusterability B(64/m), enwik8* | *6.96* | *5.44* | *3.49* | *1.89* | *0.89* | |

**R1：反轉現象普遍成立。** 三個語料都是分支越短、損失越高，m=1–2 最好。m=1 和 m=16 的差距分別是：
- prose：0.066（p=0.001）；
- code：0.047（p=0.027）；
- enwik8：0.077（p=0.001）。

在 code 和 enwik8 上，m=1 和 m=2 在統計上打平。容量準則 B_N 認為 m=16 最好，在每個語料上都把順序完全排反了。

**R2：可聚集度預測對了排序（P1 ✓），但這個檢驗很弱。** 在每個語料上 B(k) 都隨 k 遞增，所以它永遠預測「分支越長越好」。這和 R1 相符，但任何偏好長分支的準則都會猜對。

**R3：幅度預測失敗（P2 ✗）。** code 的輸入最容易聚集（B(64) = 11.4；prose 是 7.1，enwik8 是 7.0），但它的差距反而*最小*（0.047；另外兩個是 0.066 和 0.077）。

**R4：白化實驗否證了可聚集度這個解釋。** 我們對 FFN 輸入做線上 ZCA 白化（追蹤平均和共變異數，每 25 步重新算一次逆平方根），讓輸入之間的相關全部變成零。這時每個 k 的 B(k) 都約等於 0，可聚集度預測「m 怎麼選都一樣」。實際上長分支的優勢仍然存在：m=16 − m=1 = 0.049 bits/byte，是未白化差距的 74%（p=0.07，n=2）。白化本身也讓每個 m 都變差約 0.07–0.09 bits/byte。

### 解讀

- **實用準則：** 在語言模型裡使用平方樹突分支時，用**少數幾條長分支**（m=1–2），不要用布林容量 B_N 來選 m。
- **假說 2：交互作用覆蓋數，已檢驗並被否證（見下方 R5）。** 平方分支計算 z² = Σᵢ xᵢ² + 2 Σ_{i<j} sᵢsⱼ xᵢxⱼ，所以一個神經元能覆蓋 m·k(k−1)/2 對輸入（s=64 時，m = 1 到 16 分別是 2016 到 96 對）。這個解釋和資料無關，也符合 R1–R4，所以我們直接檢驗它。
- **如實回報的負面結果：** 可聚集度準則原本是事先設計、作為本專案理論貢獻的準則。它通過了弱檢驗（P1），但沒通過兩個強檢驗（P2 和白化實驗）。

### R5：把分支數、分支長度、配對數和突觸數拆開

我們在 s=64 之外加了五種 (m, k) 設定，刻意讓幾組設定的**配對覆蓋數相同，但突觸數相差 2–4 倍**（prose，各 2 個 seed；† 是新的實驗）。

| m | k | 配對數 m·k(k−1)/2 | 突觸數 m·k | bits/char（seed 數） |
|---|---|---|---|---|
| 16 | 4 | 96 | 64 | 2.181 ± 0.003 (2) |
| 1 | 16 | 120 | 16 | 2.127 ± 0.007 (2) † |
| 8 | 8 | 224 | 64 | 2.148 (1) |
| 2 | 16 | 240 | 32 | 2.132 ± 0.005 (2) † |
| 4 | 16 | 480 | 64 | 2.132 ± 0.004 (2) |
| 1 | 32 | 496 | 32 | 2.119 ± 0.004 (2) † |
| 2 | 32 | 992 | 64 | 2.126 ± 0.002 (2) |
| 16 | 16 | 1920 | 256 | 2.171 ± 0.024 (2) † |
| 4 | 32 | 1984 | 128 | 2.120 ± 0.001 (2) † |
| 1 | 64 | 2016 | 64 | 2.115 ± 0.006 (3) |

- **配對覆蓋數解釋不了損失。** 覆蓋數相同時，結果差很多：
  - m=1、k=16（16 個突觸、120 對）達到 **2.127**，遠勝 m=16、k=4（64 個突觸、96 對；2.181；p=0.024）；
  - m=16、k=16（256 個突觸、1920 對）只有 2.171，遠差於 m=1、k=64（64 個突觸、2016 對；2.115；p=0.174，n=2 對 3）。
- **突觸數也解釋不了。** 突觸多 4 倍的神經元反而可能更差。
- **能解釋的是分支數 m。** 用單一變數擬合這 10 種設定：log m 的 R² = 0.79，log k 是 0.67，log 突觸數是 0.18，log 配對數是 0.11（m 和 k 一起：0.86）。固定 m 時，分支加長只有小幅幫助（m=1 時從 16 個突觸加到 64 個，只進步約 0.012）；但多加分支，不管多長，代價都很大。

**修正後的結論。** 真正有害的是**很多條分支、在細胞體被平均**，而不是分支短或突觸少。實用準則因此更明確：這個語言模型中的樹突神經元應該只有一條（或極少數幾條）長的非線性分支。一條只有 16 個突觸的分支，就勝過容量準則推薦、有 64 個突觸的 16 分支設計。

### R6：檢驗「平均」的機制

**假說。** 平方分支的輸出 z²−1 是重尾分布（z 為高斯時是平移後的 χ²₁，超額峰度 12），所以只有一條分支的神經元很有*選擇性*。把 m 條幾乎獨立的分支平均後，根據中央極限定理，細胞體的輸入會趨近高斯分布；可學的增益只能調整尺度，無法恢復分布的形狀。我們在量測之前先寫下了兩個預測。

**(i) 細胞體輸入的峰度約隨 1/m 下降：成立。** 在已存的 prose 模型上量測（換線版；對神經元取中位數，再對層和 seed 取平均；`theory/kurtosis.py`）：

| m | 分支峰度 | 細胞體輸入峰度 | 分支峰度 ÷ m | 分支間相關 | 損失（bits/char） |
|---|---|---|---|---|---|
| 1 | 10.4 | **10.39** | 10.39 | – | 2.115 |
| 4 | 9.1 | **3.42** | 2.28 | 0.034 | 2.132 |
| 8 | 8.9 | **1.69** | 1.11 | 0.016 | 2.148 |
| 16 | 8.8 | **0.87** | 0.55 | 0.008 | 2.181 |

每條分支本身仍是重尾分布（峰度約 9），同一個神經元的分支之間幾乎不相關，而細胞體輸入的尾巴大致隨 1/m 消失（因為分支間有微小的正相關，下降得稍慢一點）。損失也照同樣的順序上升。

**(ii) 把重尾恢復就能消除懲罰：被否證。** 我們把「對分支取平均」改成「取**最大值**」（`pool: "max"`）。對獨立的 χ²₁ 分支來說，取最大值能保留多得多的尾巴（模擬的 m=16 超額峰度：取最大值 3.3，取平均 0.74）。但懲罰沒有變小：m=4：取最大值 2.143，取平均 2.132（p=0.31）；m=16：取最大值 2.190，取平均 2.181（p=0.11）。取最大值甚至略差，而且 m=16 取最大值仍遠落後於 m=1（2.115）。

**R5–R6 的結論。** 經驗規律很穩健：**損失隨分支數量增加，和突觸數、配對覆蓋數無關；而且多分支神經元的細胞體輸入會被「高斯化」。** 但用取最大值恢復重尾並沒有幫助，所以峰度下降只是伴隨現象，不是充分的原因。還有一個混淆因素：取最大值時，梯度（也就是換線的適應度）只會傳到勝出的那條分支，其他分支換線慢得多。造成分支數懲罰的機制仍是未解問題。我們回報這個規律、一個成立的預測和一個被否證的預測。

### 限制

- 新的實驗每組只有 2 個 seed；prose m=1 和 enwik8 m=1 是 3 個。
- 只測了一種模型尺寸。
- 計算 B(k) 用的稠密參考模型只有 1 個 seed。
- ρ\*(k) 的貪婪估計只是下界。
- 白化實驗、R5 和 R6 只在 prose 上做。
