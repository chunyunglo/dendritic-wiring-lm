"""Regenerate theory/README.md (Part III: how long should a dendritic branch be?) from results/*.json."""
import glob, json, os, statistics as st, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def welch(a, b):
    """Two-sided Welch t-test (no scipy): returns t, df, p. p via numerical integration of the t density."""
    import math
    ma, mb = st.mean(a), st.mean(b); va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    t = (ma - mb) / math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    f = lambda x: c * (1 + x * x / df) ** (-(df + 1) / 2)
    n, hi = 20000, abs(t); h = hi / n                     # P(|T|>|t|) = 1 - 2*int_0^|t| f
    area = h / 3 * (f(0) + f(hi) + sum((4 if i % 2 else 2) * f(i * h) for i in range(1, n)))
    return t, df, max(0.0, 1 - 2 * area)

MS = (1, 2, 4, 8, 16)
SRC = {  # corpus -> m -> result prefix (same model/budget: d=128, H=256, s=m*k=64 synapses per neuron)
    "prose": {1: "e4_m1_rw", 2: "e13_prose_m2", 4: "e4_m4_rw", 8: "e4_m8_rw", 16: "e4_m16_rw"},
    "code": {m: f"e13_code_m{m}" for m in MS},
    "enwik8": {1: "e7_S_ours", **{m: f"e13_enwik8_m{m}" for m in MS[1:]}},
}
KEY = {"prose": "prose", "code": "code", "enwik8": "enwik8"}
WHITE = {1: "e16_white_m1", 4: "e16_white_m4", 16: "e16_white_m16"}


def vals(p, key):
    return [json.load(open(f))["curve"][-1][key] for f in sorted(glob.glob(f"results/{p}_s*.json"))]


def fmt(v):
    return "–" if not v else f"{st.mean(v):.3f}" + (f" ± {st.stdev(v):.3f}" if len(v) > 1 else "") + f" ({len(v)})"


def poirazi_BN(m, s=64, d=128):
    """Poirazi & Mel (2001) capacity count B_N = log2 C(C(k+d-1, k) + m - 1, m), k = s/m (as in Roy & Basu)."""
    from math import comb, log2
    k = s // m; n = comb(k + d - 1, k)
    return sum(log2(n + i) for i in range(m)) - sum(log2(i) for i in range(1, m + 1))


C = json.load(open("results/clusterability.json"))
best = {c: min(MS, key=lambda m: st.mean(vals(SRC[c][m], KEY[c]))) for c in SRC}
gap = {c: st.mean(vals(SRC[c][16], KEY[c])) - st.mean(vals(SRC[c][1], KEY[c])) for c in SRC}
gapw = st.mean(vals(WHITE[16], "prose")) - st.mean(vals(WHITE[1], "prose"))
p116 = {c: welch(vals(SRC[c][1], KEY[c]), vals(SRC[c][16], KEY[c]))[2] for c in SRC}
pw = welch(vals(WHITE[1], "prose"), vals(WHITE[16], "prose"))[2]
dense = {c: vals(f"e13_dense_{c}", KEY[c]) for c in SRC}


def table(lang):
    h = ("Corpus", "m (branches × synapses)") if lang == "en" else ("語料", "m（分支數 × 每支突觸數）")
    out = [f"| {h[0]} | " + " | ".join(f"m={m} ({m}×{64 // m})" for m in MS) + " | dense FFN |", "|---" * 7 + "|"]
    for c in SRC:
        out.append(f"| {c} | " + " | ".join(("**" + fmt(vals(SRC[c][m], KEY[c])) + "**") if m == best[c] else fmt(vals(SRC[c][m], KEY[c]))
                                          for m in MS) + f" | {fmt(dense[c])} |")
    out.append(f"| prose, ZCA-whitened | " + " | ".join(fmt(vals(WHITE[m], "prose")) if m in WHITE else "–" for m in MS) + " | – |")
    bn = [poirazi_BN(m) for m in MS]
    out.append(("| *Poirazi–Mel capacity B_N (bits)* | " if lang == "en" else "| *Poirazi–Mel 容量 B_N（bits）* | ")
               + " | ".join(f"*{b:.0f}*" for b in bn) + " | |")
    for c in SRC:
        out.append(f"| *clusterability B(64/m), {c}* | " + " | ".join(f"*{C[c]['pred'][str(m)]:.2f}*" for m in MS) + " | |")
    return "\n".join(out)


def f3(x): return f"{x:.3f}"


S = dict(T_EN=table("en"), T_ZH=table("zh"), g_prose=f3(gap["prose"]), g_code=f3(gap["code"]), g_enw=f3(gap["enwik8"]),
         g_white=f3(gapw), keep=f"{100 * gapw / gap['prose']:.0f}", p_white=f"{pw:.2f}",
         p_prose=f"{p116['prose']:.3f}", p_code=f"{p116['code']:.3f}", p_enw=f"{p116['enwik8']:.3f}",
         Bc=f"{C['code']['pred']['1']:.1f}", Bp=f"{C['prose']['pred']['1']:.1f}", Be=f"{C['enwik8']['pred']['1']:.1f}")
tmpl = open("theory/README.tmpl.md").read()
for k, v in S.items(): tmpl = tmpl.replace("{" + k + "}", v)
open("theory/README.md", "w").write(tmpl); print("wrote theory/README.md")

# ---- R5: pair-coverage test (e18) ----
PTS = {(1, 64): "e4_m1_rw", (2, 32): "e13_prose_m2", (4, 16): "e4_m4_rw", (8, 8): "e4_m8_rw", (16, 4): "e4_m16_rw",
       **{(m, k): f"e18_m{m}k{k}" for m, k in [(1, 16), (2, 16), (1, 32), (4, 32), (16, 16)]}}


def r2(feats):
    import numpy as np
    rows = list(PTS.items()); y = np.array([st.mean(vals(p, "prose")) for _, p in rows])
    A = np.column_stack([np.ones(len(y))] + [[f(m, k) for (m, k), _ in rows] for f in feats])
    b, *_ = np.linalg.lstsq(A, y, rcond=None); r = y - A @ b
    return 1 - (r @ r) / ((y - y.mean()) @ (y - y.mean()))


from math import log2
lp, ls, lm, lk = (lambda m, k: log2(m * k * (k - 1) / 2)), (lambda m, k: log2(m * k)), (lambda m, k: log2(m)), (lambda m, k: log2(k))
R2 = dict(r2_pairs=r2([lp]), r2_syn=r2([ls]), r2_k=r2([lk]), r2_m=r2([lm]), r2_mk=r2([lm, lk]))


def ptable(lang):
    h = ("| m | k | pairs m·k(k−1)/2 | synapses m·k | bits/char (seeds) |" if lang == "en" else
         "| m | k | 配對數 m·k(k−1)/2 | 突觸數 m·k | bits/char（seed 數） |")
    out = [h, "|---|---|---|---|---|"]
    for (m, k), p in sorted(PTS.items(), key=lambda x: (x[0][0] * x[0][1] * (x[0][1] - 1), x[0][0])):
        new = p.startswith("e18")
        out.append(f"| {m} | {k} | {m * k * (k - 1) // 2} | {m * k} | {fmt(vals(p, 'prose'))}{' †' if new else ''} |")
    return "\n".join(out)


def pv(a, b): return f"{welch(vals(a, 'prose'), vals(b, 'prose'))[2]:.3f}"


s = open("theory/README.md").read()
rep = dict(P_EN=ptable("en"), P_ZH=ptable("zh"), **{k: f"{v:.2f}" for k, v in R2.items()},
           p_1_16=pv("e18_m1k16", "e4_m16_rw"), p_1_32=pv("e18_m1k32", "e4_m4_rw"), p_16_16=pv("e18_m16k16", "e4_m1_rw"),
           l_1_16=f"{st.mean(vals('e18_m1k16', 'prose')):.3f}", l_16_4=f"{st.mean(vals('e4_m16_rw', 'prose')):.3f}",
           l_16_16=f"{st.mean(vals('e18_m16k16', 'prose')):.3f}", l_1_64=f"{st.mean(vals('e4_m1_rw', 'prose')):.3f}",
           l_4_32=f"{st.mean(vals('e18_m4k32', 'prose')):.3f}")
for k, v in rep.items(): s = s.replace("{" + k + "}", v)
open("theory/README.md", "w").write(s); print("filled R5")

# ---- R6: kurtosis + max pooling ----
import torch
K = json.load(open("results/kurtosis.json"))
_z = torch.randn(1_000_000, 16, generator=torch.Generator().manual_seed(0)); _b = _z * _z - 1
_k = lambda x: (((x - x.mean()) ** 4).mean() / ((x - x.mean()) ** 2).mean() ** 2 - 3).item()


def ktable(lang):
    h = ("| m | branch kurtosis | soma-input kurtosis | branch ÷ m | branch correlation | loss (bits/char) |" if lang == "en" else
         "| m | 分支峰度 | 細胞體輸入峰度 | 分支峰度 ÷ m | 分支間相關 | 損失（bits/char） |")
    out = [h, "|---|---|---|---|---|---|"]
    for m in (1, 4, 8, 16):
        r = K[f"rw_m{m}"]; c = "–" if m == 1 else f"{r['branch_corr']:.3f}"
        out.append(f"| {m} | {r['kurt_branch']:.1f} | **{r['kurt_soma']:.2f}** | {r['kurt_branch'] / m:.2f} | {c} | {st.mean(vals(SRC['prose'][m], 'prose')):.3f} |")
    return "\n".join(out)


def maxline(lang):
    parts = []
    for m in (4, 16):
        a, b = vals(f"e19_max_m{m}", "prose"), vals(f"e4_m{m}_rw", "prose")
        parts.append((m, st.mean(a), st.mean(b), welch(a, b)[2]))
    if lang == "en":
        return "; ".join(f"m={m}: max {x:.3f} vs mean {y:.3f} (p={p:.2f})" for m, x, y, p in parts) + \
               f". Max pooling is, if anything, slightly worse, and m=16 with max stays far behind m=1 ({st.mean(vals('e4_m1_rw', 'prose')):.3f})."
    return "；".join(f"m={m}：取最大值 {x:.3f}，取平均 {y:.3f}（p={p:.2f}）" for m, x, y, p in parts) + \
           f"。取最大值甚至略差，而且 m=16 取最大值仍遠落後於 m=1（{st.mean(vals('e4_m1_rw', 'prose')):.3f}）。"


s = open("theory/README.md").read()
for k, v in dict(K_EN=ktable("en"), K_ZH=ktable("zh"), MAX_EN=maxline("en"), MAX_ZH=maxline("zh"),
                 sim_max16=f"{_k(_b.amax(1)):.1f}", sim_mean16=f"{_k(_b.mean(1)):.2f}").items():
    s = s.replace("{" + k + "}", v)
open("theory/README.md", "w").write(s); print("filled R6")
