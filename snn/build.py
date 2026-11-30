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
    en = ("Learning the wiring beats fixed wiring" if st.mean(g) < st.mean(f) else "Learning the wiring does not beat fixed wiring") + \
         (" and " + ("beats" if dw > 0 else "trails") + f" real weights by {abs(dw):.3f} bits/byte, so the Part I/II finding " +
          ("carries over to the fully spiking model." if dw > 0 else "does not carry over unchanged to the fully spiking model."))
    zh = ("學接線勝過固定接線" if st.mean(g) < st.mean(f) else "學接線沒有勝過固定接線") + \
         ("，並且" + ("勝過" if dw > 0 else "落後") + f"實數權重 {abs(dw):.3f} bits/byte，所以第一、二部分的發現" +
          ("在完整脈衝模型中仍然成立。" if dw > 0 else "在完整脈衝模型中沒有原樣成立。"))
    base = energy.block_energy()[2]; e = energy.block_energy(rates=energy.layer_rates("e17_decay_grad"), ffn_rate=energy.spike_rate("e17_decay_grad"))[2]
    rep = dict(fs_g=F(g), fs_w=F(w), fs_f=F(f), fs_pgf=f"{pgf:.3f}", fs_pgw=f"{pgw:.3f}", fs_sentence_en=en, fs_sentence_zh=zh, fs_energy=f"{e / base:.2f}")
    for k, v in rep.items(): s = s.replace("{" + k + "}", v)
open("snn/README.md", "w").write(s); print("filled stage 4" if g else "stage 4 pending")
