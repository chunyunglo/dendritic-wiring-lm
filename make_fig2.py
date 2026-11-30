"""Figure 2: external sparse-training baselines (prose, 3 seeds) and enwik8 scale ladder."""
import glob, json, statistics as st
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e5e1", "grid.linewidth": 0.6, "axes.axisbelow": True})

def final(prefix, key):
    v = [json.load(open(f))["curve"][-1][key] for f in glob.glob(f"results/{prefix}_s*.json")]
    return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0, len(v)) if v else None

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw=dict(width_ratios=[1, 1.25]))
rows = [("Dense (real w)", "e5_densesq128", GRAY), ("SET", "e6_set", BLUE), ("RigL", "e6_rigl", BLUE),
        ("Sparse fixed (real w)", "e6_static", BLUE), ("Edge-popup", "e6_edgepopup", ORANGE),
        ("Binary fixed (±1)", "e4_m1_static", ORANGE), ("Binary rewired (±1), ours", "e4_m1_rw", AQUA)]
for i, (lab, p, c) in enumerate(rows):
    m, s, n = final(p, "prose")
    ax[0].barh(i, m - 2.08, left=2.08, color=c, height=0.62, xerr=s, error_kw=dict(ecolor=INK2, lw=1))
    ax[0].text(m + s + 0.002, i, f"{m:.3f}", va="center", fontsize=8, color=INK)
ax[0].set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8); ax[0].invert_yaxis()
ax[0].set_xlim(2.08, 2.17); ax[0].set_xlabel("validation bits / char (lower is better)"); ax[0].grid(axis="y", visible=False)
ax[0].set_title("(a) prose, 3 seeds: equal synapses & fan-in", loc="left", fontsize=9, color=INK)

meth = [("static", "Sparse fixed", "#9ec5f0"), ("rigl", "RigL", BLUE),
        ("edgepopup", "Edge-popup", ORANGE), ("binfixed", "Binary fixed", "#f5b38f"), ("ours", "Binary rewired (ours)", AQUA)]
w = 0.13
for j, (k, lab, c) in enumerate(meth):
    for i, sz in enumerate(["S", "M"]):
        r = final(f"e7_{sz}_{k}", "enwik8")
        if r is None: continue
        ref = final(f"e7_{sz}_densesq", "enwik8")[0]
        x = i + (j - 2) * w
        ax[1].bar(x, r[0] - ref, width=w - 0.015, color=c, yerr=r[1], error_kw=dict(ecolor=INK2, lw=0.8),
                  label=lab if i == 0 else None)
ax[1].axhline(0, color=INK2, lw=0.8); ax[1].text(1.42, 0.001, "dense = 0", fontsize=7.5, color=INK2, ha="right", va="bottom")
ax[1].set_xticks([0, 1], ["S: 2 layers, d=128", "M: 4 layers, d=256"])
ax[1].set_ylabel("Δ bits/byte vs dense (lower is better)"); ax[1].grid(axis="x", visible=False)
ax[1].legend(frameon=False, fontsize=7.5, ncol=2)
ax[1].set_title("(b) enwik8: gap to dense real weights across scale", loc="left", fontsize=9, color=INK)
fig.tight_layout(); fig.savefig("figures/fig2.png", dpi=200); print("saved fig2.png")
