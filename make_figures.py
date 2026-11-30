"""Figure 1 for the report. Reads results/*.json and results/mechanism.json."""
import glob, json, re, statistics as st
from math import comb, log2
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
INK, INK2 = "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e5e1", "grid.linewidth": 0.6, "axes.axisbelow": True})


def final(prefix):
    v = [json.load(open(f))["curve"][-1]["prose"] for f in glob.glob(f"results/{prefix}_s*.json")]
    return st.mean(v), (st.stdev(v) if len(v) > 1 else 0), len(v)


fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))

# (a) main comparison at 32k first-layer synapses
rows = [("Dense, GELU\n(real w)", "e1_dense128", GRAY), ("Dense, squared\n(real w)", "e5_densesq128", GRAY),
        ("Sparse fixed\n(real w, sq)", "e5_m1_learnw", BLUE), ("Binary fixed\n(±1, sq)", "e4_m1_static", ORANGE),
        ("Binary rewired\n(±1, sq)  ours", "e4_m1_rw", AQUA), ("Binary rewired\n(±1, linear)", "e5_lin_m1_rw", ORANGE)]
for i, (lab, p, c) in enumerate(rows):
    m, s, n = final(p)
    ax[0].barh(i, m - 2.05, left=2.05, color=c, height=0.62, xerr=s, error_kw=dict(ecolor=INK2, lw=1))
    ax[0].text(m + s + 0.003, i, f"{m:.3f}", va="center", color=INK, fontsize=8)
ax[0].set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=7.5); ax[0].invert_yaxis()
ax[0].set_xlim(2.05, 2.19); ax[0].set_xlabel("validation bits / char (lower is better)")
ax[0].set_title("(a) equal synapses (32k) & trainable params", loc="left", fontsize=9, color=INK)
ax[0].grid(axis="y", visible=False)

# (b) dendrite count: static vs rewired + capacity B_N (separate panel row, normalised in text)
ms = [1, 4, 8, 16]
stat = {1: "e4_m1_static", 4: "e3_m4", 8: "e1_sq_static", 16: "e4_m16_static"}
rw = {1: "e4_m1_rw", 4: "e4_m4_rw", 8: "e1b_sq_R50_b99_stop", 16: "e4_m16_rw"}
for d, c, lab in [(stat, ORANGE, "binary fixed"), (rw, AQUA, "binary rewired")]:
    y = [final(d[m]) for m in ms]
    ax[1].errorbar(ms, [a[0] for a in y], yerr=[a[1] for a in y], color=c, lw=2, marker="o", ms=6, capsize=3, label=lab)
ax[1].set_xscale("log", base=2); ax[1].set_xticks(ms, [f"m={m}\nk={64//m}" for m in ms])
ax[1].axvline(16, color=GRAY, ls="--", lw=1); ax[1].text(15, 2.118, "capacity $B_N$\noptimum\n(paper's rule)", ha="right", fontsize=7.5, color=INK2)
ax[1].set_ylabel("validation bits / char"); ax[1].legend(frameon=False, fontsize=8, loc="upper left")
ax[1].set_title("(b) fewer, longer branches win", loc="left", fontsize=9, color=INK)

# (c) mechanism: branch alignment
mech = json.load(open("results/mechanism.json"))
def al(prefix, key):
    v = [r[key] for k, rs in mech.items() if re.fullmatch(prefix + r"_s\d", k) for r in rs]
    return st.mean(v)
x = range(len(ms)); w = 0.26
for j, (key, c, lab) in enumerate([("align", AQUA, "rewired wiring"), ("align_shuffled", BLUE, "shuffled across branches"),
                                    ("align_random", GRAY, "random wiring")]):
    ax[2].bar([i + (j - 1) * w for i in x], [al(f"e4_m{m}_rw", key) - 1 for m in ms], width=w - 0.03, color=c, label=lab)
ax[2].set_xticks(list(x), [f"m={m}" for m in ms]); ax[2].set_ylabel("branch alignment  a − 1")
ax[2].legend(frameon=False, fontsize=8); ax[2].grid(axis="x", visible=False)
ax[2].set_title("(c) rewiring clusters aligned inputs; bound ∝ (k−1)", loc="left", fontsize=9, color=INK)
fig.tight_layout(); fig.savefig("figures/fig1.png", dpi=200); print("saved fig1.png")
