"""Regenerate snn/README.md from snn/README.tmpl.md and results/*.json."""
import glob, json, statistics as st, subprocess, sys
py = sys.executable
tab = {l: subprocess.run([py, "snn/report.py", l], capture_output=True, text=True, check=True).stdout.strip() for l in ("en", "zh")}
v = [json.load(open(f))["curve"][-1]["enwik8"] for f in glob.glob("results/e12_S_efb_m1_b998_s*.json")]
e = f"{st.mean(v):.3f}" + (f" ± {st.stdev(v):.3f}" if len(v) > 1 else "") + f", n={len(v)}"
s = open("snn/README.tmpl.md").read().replace("{tables_en}", tab["en"]).replace("{tables_zh}", tab["zh"])
s = s.replace("{efbt_en}", e).replace("{efbt_zh}", e)
open("snn/README.md", "w").write(s); print("wrote snn/README.md")

# ---- Stage 4 placeholders (full SNN with decayed spiking attention) ----
sys.path.insert(0, "snn"); import energy
src = open("build_readme.py").read(); exec(src[src.index("def welch"):src.index("\ndef vals")])
fv = lambda p: [json.load(open(f))["curve"][-1]["enwik8"] for f in sorted(glob.glob(f"results/{p}_s*.json"))]
F = lambda v: f"{st.mean(v):.3f}" + (f" ± {st.stdev(v):.3f}" if len(v) > 1 else "") + f" (n={len(v)})"
g, w, f = fv("e17_decay_grad"), fv("e17_decay_learnw"), fv("e17_decay_fixed")
s = open("snn/README.md").read()
if g and w and f:
    pgf, pgw = welch(g, f)[2], welch(g, w)[2]
    dw = st.mean(w) - st.mean(g)
    n = len(g); sig = lambda q: "significant" if q < 0.05 else ("borderline" if q < 0.1 else "not significant")
    zsig = lambda q: "顯著" if q < 0.05 else ("邊緣顯著" if q < 0.1 else "不顯著")
    en = (f"The ranking is the same as in Parts I–II (rewired wiring < real weights < fixed wiring). With n={n}, wiring vs fixed wiring is "
          f"{sig(pgf)} and wiring vs real weights ({dw:.3f} bits/byte) is {sig(pgw)}. Full spiking costs about {st.mean(g) - 2.291:.2f} bits/byte "
          f"relative to the ANN of Part I (2.291), compared with 0.15 for the hybrid model.")
    zh = (f"排序和第一、二部分相同（換線 < 實數權重 < 固定接線）。n={n} 時，換線 vs 固定接線{zsig(pgf)}，換線 vs 實數權重（差 {dw:.3f} bits/byte）{zsig(pgw)}。"
          f"完整脈衝化相對第一部分的 ANN（2.291）約損失 {st.mean(g) - 2.291:.2f} bits/byte，混合式模型則是 0.15。")
    base = energy.block_energy()[2]; e = energy.block_energy(rates=energy.layer_rates("e17_decay_grad"), ffn_rate=energy.spike_rate("e17_decay_grad"))[2]
    rep = dict(fs_g=F(g), fs_w=F(w), fs_f=F(f), fs_pgf=f"{pgf:.3f}", fs_pgw=f"{pgw:.3f}", fs_sentence_en=en, fs_sentence_zh=zh, fs_energy=f"{e / base:.2f}")
    for k, v in rep.items(): s = s.replace("{" + k + "}", v)
open("snn/README.md", "w").write(s); print("filled stage 4" if g else "stage 4 pending")
