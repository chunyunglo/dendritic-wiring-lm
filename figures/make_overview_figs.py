"""Overview figures for the README (SNN focus), computed from results/*.json.  Usage: python figures/make_overview_figs.py"""
import glob, json, math, os, statistics as st, sys
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.chdir(ROOT)
sys.path.insert(0, "snn"); import energy

# palette (reference categorical slots + neutral ink); identity is also given by labels, never color alone
WIRE, WEIGHT, FIXED, LOCAL = "#2a78d6", "#eb6834", "#8a8984", "#6250d6"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.titleweight": "bold", "axes.titlesize": 10,
                     "figure.facecolor": "white", "savefig.facecolor": "white"})


def vals(p, key="enwik8"):
    return [json.load(open(f))["curve"][-1][key] for f in sorted(glob.glob(f"results/{p}_s*.json"))]


def welch_p(a, b):
    src = open("build_readme.py").read(); ns = {"st": st}; exec(src[src.index("def welch"):src.index("\ndef vals")], ns)
    return ns["welch"](a, b)[2]


def bars(ax, items, title, ylabel=True):
    for i, (lab, p, c) in enumerate(items):
        v = vals(p); m, s = st.mean(v), (st.stdev(v) if len(v) > 1 else 0)
        ax.bar(i, m, width=0.62, color=c, edgecolor="white", linewidth=2, zorder=2)
        ax.errorbar(i, m, yerr=s, color=INK, capsize=3, lw=1, zorder=3)
        ax.scatter([i + (j - (len(v) - 1) / 2) * 0.07 for j in range(len(v))], v, s=9, color="white", edgecolor=INK, lw=0.6, zorder=4)
        ax.text(i, m + s + 0.004, f"{m:.3f}", ha="center", va="bottom", fontsize=8, color=INK)
    lo = min(min(vals(p)) for _, p, _ in items); hi = max(max(vals(p)) for _, p, _ in items)
    ax.set_ylim(lo - 0.04, hi + 0.06); ax.set_xticks(range(len(items))); ax.set_xticklabels([l for l, _, _ in items], fontsize=8)
    ax.set_title(title, loc="left");
    if ylabel: ax.set_ylabel("bits/byte (lower is better)")
    pw = welch_p(vals(items[0][1]), vals(items[1][1]))
    ax.text(0.98, 0.97, f"wiring vs weights: p={pw:.3f}\nn={len(vals(items[0][1]))} seeds", transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=INK2)


# ---- Fig 1: wiring vs weights, ANN -> hybrid SNN -> full SNN ----
fig, axs = plt.subplots(1, 3, figsize=(10, 3.4))
lab = lambda a, b, c, d=None: [("rewired\n±1 wiring", a, WIRE), ("real weights\n(fixed graph)", b, WEIGHT), ("fixed\n±1 wiring", c, FIXED)] + \
                               ([("three-factor\nlocal rewiring", d, LOCAL)] if d else [])
bars(axs[0], lab("e7_S_ours", "e7_S_static", "e7_S_binfixed", "e10_S_efb"), "a  ANN (GELU soma)")
bars(axs[1], lab("e11_S_spk_grad", "e11_S_spk_learnw", "e11_S_spk_fixed", "e11_S_spk_efb"), "b  Hybrid SNN (LIF soma)", False)
bars(axs[2], lab("e17_decay_grad", "e17_decay_learnw", "e17_decay_fixed"), "c  Fully spiking Transformer", False)
fig.suptitle("Learning the wiring vs learning weights on the same sparse graph (enwik8, 2-layer d=128; y-axes differ per panel)",
             x=0.01, ha="left", fontsize=9.5, color=INK)
fig.tight_layout(); fig.savefig("figures/fig_wiring_vs_weights.png", dpi=200); plt.close(fig)

# ---- Fig 2: time steps T ----
fig, ax = plt.subplots(figsize=(5, 3.2))
Ts = [1, 2, 4, 8, 16]
for name, c, pre, ref in (("rewired ±1 wiring", WIRE, "grad", "e11_S_spk_grad"), ("real weights (fixed graph)", WEIGHT, "learnw", "e11_S_spk_learnw")):
    ms, ss = [], []
    for t in Ts:
        v = vals(ref if t == 4 else f"e14_T{t}_{pre}"); ms.append(st.mean(v)); ss.append(st.stdev(v))
    ax.errorbar(Ts, ms, yerr=ss, color=c, lw=2, marker="o", ms=5, capsize=3, label=name)
ax.set_xscale("log", base=2); ax.set_xticks(Ts); ax.set_xticklabels(Ts); ax.set_xlim(0.8, 20)
ax.set_xlabel("LIF time steps T"); ax.set_ylabel("bits/byte (lower is better)")
ax.set_title("Hybrid SNN: wiring beats weights at every T", loc="left"); ax.legend(frameon=False, fontsize=8, loc="upper right")
fig.tight_layout(); fig.savefig("figures/fig_time_steps.png", dpi=200); plt.close(fig)

# ---- Fig 3: what attention costs (ladder) ----
D = json.load(open("results/diag_fullsnn.json"))
rows = [("ANN (real attention, GELU FFN)", st.mean(vals("e7_S_ours")), FIXED),
        ("Hybrid SNN (real attention, spiking FFN)", st.mean(vals("e11_S_spk_grad")), WIRE),
        ("Full SNN, spiking attention + decay (ours)", st.mean(vals("e17_decay_grad")), WIRE),
        ("Full SNN, spiking attention, plain sum", st.mean(vals("e15_full_grad")), WEIGHT)]
fig, ax = plt.subplots(figsize=(7, 2.9))
for i, (l, v, c) in enumerate(rows[::-1]):
    ax.barh(i, v, height=0.6, color=c, edgecolor="white", lw=2, zorder=2); ax.text(v + 0.03, i, f"{v:.2f}", va="center", fontsize=8, color=INK)
ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]], fontsize=8)
for name, v in (("bigram", D["ngram_val_bpc"]["bigram"]), ("trigram", D["ngram_val_bpc"]["trigram"])):
    ax.axvline(v, color=INK2, ls="--", lw=1); ax.text(v + 0.04, -0.62, f"{name}\n{v:.2f}", fontsize=7, color=INK2, ha="left", va="bottom")
ax.set_ylim(-0.7, len(rows) - 0.5); ax.set_xlim(0, 4.4); ax.set_xlabel("bits/byte on enwik8 (lower is better)"); ax.grid(axis="y", visible=False)
ax.set_title("Softmax-free spiking attention needs a causal decay", loc="left")
fig.tight_layout(); fig.savefig("figures/fig_attention.png", dpi=200); plt.close(fig)

# ---- Fig 4: branch-count law ----
SRC = {"prose": {1: "e4_m1_rw", 2: "e13_prose_m2", 4: "e4_m4_rw", 8: "e4_m8_rw", 16: "e4_m16_rw"},
       "code": {m: f"e13_code_m{m}" for m in (1, 2, 4, 8, 16)},
       "enwik8": {1: "e7_S_ours", **{m: f"e13_enwik8_m{m}" for m in (2, 4, 8, 16)}}}
fig, axs = plt.subplots(1, 2, figsize=(10, 3.5))
ax = axs[0]
for (c, col) in zip(SRC, (WIRE, WEIGHT, "#1baf7a")):
    ms = [1, 2, 4, 8, 16]; base = st.mean(vals(SRC[c][1], c))
    y = [st.mean(vals(SRC[c][m], c)) - base for m in ms]
    ax.plot(ms, y, color=col, lw=2, marker="o", ms=5); ax.text(17.5, y[-1], c, color=INK, va="center", fontsize=8)
ax.axvline(16, color=INK2, ls=":", lw=1); ax.text(15.3, 0.002, "capacity rule\n(Roy & Basu) picks m=16", ha="right", fontsize=7.5, color=INK2)
ax.set_xscale("log", base=2); ax.set_xticks([1, 2, 4, 8, 16]); ax.set_xticklabels([1, 2, 4, 8, 16]); ax.set_xlim(0.8, 30)
ax.set_xlabel("branches per neuron m (64 synapses each neuron)"); ax.set_ylabel("loss increase vs m=1")
ax.set_title("a  Fewer branches is better on every corpus", loc="left")
ax = axs[1]
PTS = {(1, 64): "e4_m1_rw", (2, 32): "e13_prose_m2", (4, 16): "e4_m4_rw", (8, 8): "e4_m8_rw", (16, 4): "e4_m16_rw",
       **{(m, k): f"e18_m{m}k{k}" for m, k in [(1, 16), (2, 16), (1, 32), (4, 32), (16, 16)]}}
SEQ = {1: "#9ec5f4", 2: "#6aa5ec", 4: "#2a78d6", 8: "#1c5aa8", 16: "#0e3567"}           # one hue, light -> dark = more branches
for (m, k), p in PTS.items():
    v = st.mean(vals(p, "prose")); ax.scatter(m * k, v, s=55, color=SEQ[m], edgecolor="white", lw=1.5, zorder=3)
    ax.annotate(f"m={m}, k={k}", (m * k, v), xytext=(5, 3), textcoords="offset points", fontsize=7, color=INK2)
ax.set_xscale("log", base=2); ax.set_xticks([16, 32, 64, 128, 256]); ax.set_xticklabels([16, 32, 64, 128, 256]); ax.set_xlim(12, 520)
ax.set_xlabel("synapses per neuron (m × k)"); ax.set_ylabel("bits/char on prose (lower is better)")
ax.set_title("b  Branch count, not synapse count, sets the loss", loc="left")
for m in SEQ: ax.scatter([], [], s=40, color=SEQ[m], label=f"m={m}")
ax.legend(frameon=False, fontsize=7.5, title="branches", title_fontsize=7.5, loc="upper left")
fig.tight_layout(); fig.savefig("figures/fig_branch_law.png", dpi=200); plt.close(fig)

# ---- Fig 5: energy vs accuracy (projections + FFN of both blocks, 45 nm) ----
d, L = 128, 2
proj = L * 4 * d * d * energy.E_MAC / 1e3
pts = [("Dense ANN", energy.block_energy()[2], st.mean(vals("e7_S_densesq")), FIXED),
       ("ANN, rewired ±1 (Part I)", proj + energy.ffn_energy("binary_ann", d, 2 * d, d // 2, L)[2], st.mean(vals("e7_S_ours")), WIRE),
       ("Hybrid SNN", proj + energy.ffn_energy("binary_spiking", d, 2 * d, d // 2, L, rate=energy.spike_rate("e11_S_spk_grad"))[2],
        st.mean(vals("e11_S_spk_grad")), WIRE),
       ("Full SNN (decayed attention)", energy.block_energy(rates=energy.layer_rates("e17_decay_grad"), ffn_rate=energy.spike_rate("e17_decay_grad"))[2],
        st.mean(vals("e17_decay_grad")), WIRE)]
base = pts[0][1]
fig, ax = plt.subplots(figsize=(5.6, 3.4))
for l, e, a, c in pts:
    ax.scatter(e / base, a, s=70, color=c, edgecolor="white", lw=1.5, zorder=3)
    off = {"Dense ANN": (-14, -22), "ANN, rewired ±1 (Part I)": (14, 20)}.get(l, (8, 0))
    ax.annotate(f"{l}\n{e / base:.2f}×, {a:.2f}", (e / base, a), xytext=off, textcoords="offset points", fontsize=7.5, color=INK, va="center",
                ha="right" if off[0] < 0 else "left", arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6) if l != "Hybrid SNN" and "Full" not in l else None)
ax.set_xlim(0.25, 1.6); ax.set_ylim(2.12, 2.85); ax.set_xlabel("estimated energy per token, relative to dense ANN\n(attention projections + FFN, 45 nm; scores/embeddings excluded)")
ax.set_ylabel("bits/byte on enwik8 (lower is better)"); ax.set_title("Energy vs accuracy", loc="left")
fig.tight_layout(); fig.savefig("figures/fig_energy.png", dpi=200); plt.close(fig)
json.dump({l: dict(energy_rel=e / base, bpb=a) for l, e, a, _ in pts}, open("results/overview_energy.json", "w"), indent=1)
print("saved 5 figures")
