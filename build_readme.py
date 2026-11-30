"""Fill docs/README.{en,zh}.tmpl.md with numbers computed from results/*.json -> README.md, README.zh-TW.md."""
import datetime, glob, json, re, statistics as st


def runs(prefix, key):
    return [json.load(open(f)) for f in sorted(glob.glob(f"results/{prefix}_s*.json"))]


def stat(prefix, key):
    v = [r["curve"][-1][key] for r in runs(prefix, key)]
    return (st.mean(v), st.stdev(v) if len(v) > 1 else None, len(v)) if v else None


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


def vals(prefix, key):
    return [r["curve"][-1][key] for r in runs(prefix, key)]


def fmt(r, bold=False):
    if r is None: return "–"
    m, s, n = r
    t = f"{m:.3f}" + (f" ± {s:.3f}" if s is not None else "") + (f" (n={n})" if n != 3 else "")
    return f"**{t}**" if bold else t


def params(prefix):
    """Effective trainable params: masked-out zeros of SET/RigL/static are not counted."""
    r = runs(prefix, None)[0]; c = r["cfg"]; n = r["trainable_params"]
    if c.get("ffn") in ("static", "set", "rigl"):
        n -= c["L"] * (c["d"] * c["H"] - c["H"] * c["k"])
    return n


V = {"date": datetime.date.today().isoformat()}
P = {k: stat(p, "prose") for k, p in dict(dense="e5_densesq128", set="e6_set", rigl="e6_rigl", static="e6_static",
                                           ep="e6_edgepopup", binfix="e4_m1_static", ours="e4_m1_rw").items()}
for k, r in P.items(): V[f"P_{k}"] = f"{r[0]:.3f}"
E = {(z, k): stat(f"e7_{z}_{k}", "enwik8") for z in "SM" for k in
     ["densesq", "static", "rigl", "edgepopup", "binfixed", "ours"]}
for z in "SM":
    for k, short in [("densesq", "dense"), ("rigl", "rigl"), ("ours", "ours"), ("binfixed", "binfix"), ("edgepopup", "ep")]:
        r = E[(z, k)]; V[f"{z}_{short}"] = f"{r[0]:.3f}" if r else "–"
V["M_gap_rigl"] = f"{E[('M', 'ours')][0] - E[('M', 'rigl')][0]:+.3f}".replace("+", "")
V["S_syn"] = f"{runs('e7_S_ours', None)[0]['first_layer_synapses']:,}"
V["M_syn"] = f"{runs('e7_M_ours', None)[0]['first_layer_synapses']:,}"

LAB = {"densesq": ("the dense layer", "稠密層"), "static": ("sparse-fixed", "固定稀疏"), "rigl": ("RigL", "RigL"),
       "edgepopup": ("edge-popup", "edge-popup"), "binfixed": ("binary-fixed", "固定二值")}
for z, zn in [("S", "S"), ("M", "M")]:
    o = E[(z, "ours")][0]
    tied = [k for k in LAB if E[(z, k)] and abs(E[(z, k)][0] - o) < 0.0015]
    better = [k for k in LAB if E[(z, k)] and E[(z, k)][0] < o and k not in tied]
    worse = [k for k in LAB if E[(z, k)] and E[(z, k)][0] > o and k not in tied]
    w_en = ", ".join(LAB[k][0] for k in worse); w_zh = "、".join(LAB[k][1] for k in worse)
    if not better and tied:
        t_en = " and ".join(LAB[k][0] for k in tied); t_zh = "、".join(LAB[k][1] for k in tied)
        V[f"{z}_claim_en"] = f"At {zn}, binary rewiring ({o:.3f}) is tied with {t_en} for the best result, ahead of {w_en}."
        V[f"{z}_claim_zh"] = f"在 {zn} 尺寸，二值換線（{o:.3f}）和 {t_zh} 並列最佳，並勝過{w_zh}。"
    elif not better:
        V[f"{z}_claim_en"] = f"At {zn}, binary rewiring is the best method ({o:.3f}), ahead of {w_en}."
        V[f"{z}_claim_zh"] = f"在 {zn} 尺寸，二值換線是表現最好的方法（{o:.3f}），勝過{w_zh}。"
    else:
        b_en = ", ".join(f"{LAB[k][0]} ({E[(z, k)][0]:.3f}, {o - E[(z, k)][0]:.3f} better)" for k in better)
        b_zh = "、".join(f"{LAB[k][1]}（{E[(z, k)][0]:.3f}，好 {o - E[(z, k)][0]:.3f}）" for k in better)
        V[f"{z}_claim_en"] = f"At {zn}, binary rewiring ({o:.3f}) is behind only {b_en}, and ahead of {w_en}."
        V[f"{z}_claim_zh"] = f"在 {zn} 尺寸，二值換線（{o:.3f}）只輸給 {b_zh}，並勝過{w_zh}。"

T = {z: welch(vals(f"e7_{z}_ours", "enwik8"), vals(f"e7_{z}_rigl", "enwik8")) for z in "SM"}
nS, nM = E[("S", "ours")][2], E[("M", "ours")][2]
V["seed_note_en"] = ("Welch t-tests of binary rewiring against RigL (n=" + f"{nS}" + " seeds each): "
                     f"S: t={T['S'][0]:.2f}, p={T['S'][2]:.2f}; M: t={T['M'][0]:.2f}, p={T['M'][2]:.2f}. "
                     + ("Neither difference is significant at p<0.05." if min(T[z][2] for z in "SM") >= 0.05 else
                        "At least one difference is significant at p<0.05; see the sign of t (positive = RigL better)."))
V["seed_note_zh"] = ("二值換線對 RigL 的 Welch t 檢定（各 n=" + f"{nS}" + " 個 seed）："
                     f"S：t={T['S'][0]:.2f}，p={T['S'][2]:.2f}；M：t={T['M'][0]:.2f}，p={T['M'][2]:.2f}。"
                     + ("兩者的差異在 p<0.05 下都不顯著。" if min(T[z][2] for z in "SM") >= 0.05 else
                        "至少一個差異在 p<0.05 下顯著（t 為正代表 RigL 較好）。"))

R25, R50, R12 = stat("e9_M_ours_R25", "enwik8"), stat("e7_M_ours", "enwik8"), stat("e9_M_ours_R12", "enwik8")
tr = welch(vals("e9_M_ours_R25", "enwik8"), vals("e7_M_ours", "enwik8"))
V["rate_table_en"] = ("| Rewiring interval at M (k=128) | max. fraction of a neuron's synapses replaced | bits/byte |\n|---|---|---|\n"
    f"| every 50 steps (default) | 31% | {fmt(R50)} |\n| **every 25 steps (scaled with k, = S budget)** | 62% | {fmt(R25)} |\n"
    f"| every 12 steps | 130% | {fmt(R12)} |")
V["rate_table_zh"] = ("| M 尺寸（k=128）的換線間隔 | 神經元突觸最多可被替換的比例 | bits/byte |\n|---|---|---|\n"
    f"| 每 50 步（預設） | 31% | {fmt(R50)} |\n| **每 25 步（依 k 等比，和 S 相同預算）** | 62% | {fmt(R25)} |\n"
    f"| 每 12 步 | 130% | {fmt(R12)} |")
V["rate_p"] = f"{tr[2]:.2f}"; V["rate_gap"] = f"{R25[0]-E[('M','rigl')][0]:.3f}"

ep_wins = sum([P["ours"][0] < P["ep"][0]] + [E[(z, "ours")][0] < E[(z, "edgepopup")][0] for z in "SM"])
V["ep_phrase_en"] = f"beats the weight-free supermask baseline (edge-popup) in {ep_wins} of 3 settings"
V["ep_phrase_zh"] = f"並在 3 個設定中有 {ep_wins} 個勝過同樣不學權重的 supermask 基線（edge-popup）"

best_P = min(r[0] for r in P.values() if r)
rows = [("Dense, all-to-all", "稠密全連接", "32-bit weight", "32 位元權重", "e5_densesq128", "dense"),
        ("SET (Mocanu 2018)", "SET (Mocanu 2018)", "index + 32-bit weight", "索引 + 32 位元權重", "e6_set", "set"),
        ("RigL (Evci 2020)", "RigL (Evci 2020)", "index + 32-bit weight", "索引 + 32 位元權重", "e6_rigl", "rigl"),
        ("Sparse fixed, real weights", "固定稀疏 + 實數權重", "index + 32-bit weight", "索引 + 32 位元權重", "e6_static", "static"),
        ("Edge-popup (Ramanujan 2020)", "Edge-popup (Ramanujan 2020)", "32-bit score per *possible* edge", "每條*可能*連線一個 32 位元分數", "e6_edgepopup", "ep"),
        ("Binary ±1, fixed wiring", "二值 ±1，固定接線", "index + 1 bit", "索引 + 1 bit", "e4_m1_static", "binfix"),
        ("**Binary ±1, rewired (ours)**", "**二值 ±1 + 換線（本文）**", "**index + 1 bit**", "**索引 + 1 bit**", "e4_m1_rw", "ours")]
note_en = "{:,}".format
tab_en, tab_zh = [], []
for en, zh, se, sz, p, k in rows:
    cell = fmt(P[k], bold=(k == "ours"))
    tab_en.append(f"| {en} | {se} | {params(p):,} | {cell} |"); tab_zh.append(f"| {zh} | {sz} | {params(p):,} | {cell} |")
V["prose_table_en"], V["prose_table_zh"] = "\n".join(tab_en), "\n".join(tab_zh)

names = [("densesq", "Dense, all-to-all (real w)", "稠密全連接（實數權重）"), ("static", "Sparse fixed (real w)", "固定稀疏（實數權重）"),
         ("rigl", "RigL (real w)", "RigL（實數權重）"), ("edgepopup", "Edge-popup (scores)", "Edge-popup（分數）"),
         ("binfixed", "Binary ±1, fixed", "二值 ±1，固定接線"), ("ours", "**Binary ±1, rewired (ours)**", "**二值 ±1 + 換線（本文）**")]
best = {z: min(E[(z, k)][0] for k, *_ in names if E[(z, k)]) for z in "SM"}
te, tz = [], []
for k, en, zh in names:
    c = [fmt(E[(z, k)], bold=E[(z, k)] is not None and abs(E[(z, k)][0] - best[z]) < 1e-9) for z in "SM"]
    te.append(f"| {en} | {c[0]} | {c[1]} |"); tz.append(f"| {zh} | {c[0]} | {c[1]} |")
V["enwik_table_en"], V["enwik_table_zh"] = "\n".join(te), "\n".join(tz)

mech = json.load(open("results/mechanism.json"))
def al(prefix, key):
    v = [r[key] for k, rs in mech.items() if re.fullmatch(prefix + r"_s\d", k) for r in rs]
    return st.mean(v) if v else None
ms = [1, 4, 8, 16]
def row(lab, prefix_fn, key):
    vals = [al(prefix_fn(m), key) for m in ms]
    return f"| {lab} | " + " | ".join("–" if v is None else f"{v:.2f}" for v in vals) + " |"
hdr = "| | m=1 | m=4 | m=8 | m=16 |\n|---|---|---|---|---|\n"
static = lambda m: f"e4_m{m}_static"
V["mech_table_en"] = hdr + "\n".join([row("rewired", lambda m: f"e4_m{m}_rw", "align"),
    row("rewired, synapses shuffled across branches within each neuron", lambda m: f"e4_m{m}_rw", "align_shuffled"),
    row("fixed random wiring (after training)", static, "align"), row("fresh random wiring", lambda m: f"e4_m{m}_rw", "align_random")])
V["mech_table_zh"] = hdr + "\n".join([row("換線", lambda m: f"e4_m{m}_rw", "align"),
    row("換線後，把突觸在同一神經元的分支間打散", lambda m: f"e4_m{m}_rw", "align_shuffled"),
    row("固定隨機接線（訓練後）", static, "align"), row("全新隨機接線", lambda m: f"e4_m{m}_rw", "align_random")])
V["a_rw1"], V["a_fix1"] = f"{al('e4_m1_rw', 'align'):.2f}", f"{al('e4_m1_static', 'align'):.2f}"
V["a_rw4"], V["a_sh4"] = f"{al('e4_m4_rw', 'align'):.2f}", f"{al('e4_m4_rw', 'align_shuffled'):.2f}"

for tmpl, out, lang in [("docs/README.en.tmpl.md", "docs/PART1.md", "en"), ("docs/README.zh.tmpl.md", "docs/PART1.zh-TW.md", "zh")]:
    s = open(tmpl).read()
    def sub(mo):
        k = mo.group(1)
        if k in ("prose_table", "enwik_table", "mech_table", "rate_table"): return V[f"{k}_{lang}"]
        return V.get(k, mo.group(0))
    s = re.sub(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", sub, s)
    left = [k for k in re.findall(r"\{([A-Za-z_][A-Za-z0-9_]*)\}", s) if k in V or k.endswith("_table")]
    assert not left, left
    open(out, "w").write(s); print("wrote", out)
