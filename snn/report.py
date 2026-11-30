"""Markdown tables for Part II, computed from results/*.json.  Usage: python snn/report.py [en|zh]"""
import glob, json, os, statistics as st, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import energy

LANG = sys.argv[1] if len(sys.argv) > 1 else "en"


def vals(prefix, key="enwik8"):
    return [json.load(open(f))["curve"][-1][key] for f in sorted(glob.glob(f"results/{prefix}_s*.json"))]


def fmt(prefix, bold=False):
    v = vals(prefix)
    if not v: return "–"
    t = f"{st.mean(v):.3f}" + (f" ± {st.stdev(v):.3f}" if len(v) > 1 else "") + (f" (n={len(v)})" if len(v) != 3 else "")
    return f"**{t}**" if bold else t


def rate(prefix):
    r = [json.load(open(f))["curve"][-1].get("spike_rate") for f in glob.glob(f"results/{prefix}_s*.json")]
    r = [x for x in r if x is not None]
    return f"{st.mean(r):.2f}" if r else "–"


T = {"en": dict(fit="Rewiring fitness", local="local?", res="bits/byte", yes="yes", no="no",
                grad="backprop gradient (Part I)", none="*no rewiring (fixed wiring)*", efb="three-factor: pre × local derivative × random broadcast error",
                efbt="three-factor + stricter margin + longer averaging", rnd="random rewiring", rh="reward-modulated Hebbian (R-STDP analogue)",
                hb="Hebbian (STDP analogue)", soma="Soma / learning", rate="spike rate",
                s_grad="LIF, rewiring by surrogate gradient", s_efb="LIF, rewiring by three-factor rule (local)", s_fix="LIF, fixed binary wiring",
                s_lw="LIF, fixed sparse wiring + real weights", a_grad="ANN soma (GELU), rewiring by backprop (Part I)"),
     "zh": dict(fit="換線適應度", local="局部？", res="bits/byte", yes="是", no="否",
                grad="反向傳播梯度（第一部分）", none="*不換線（固定接線）*", efb="三因子：突觸前 × 局部導數 × 隨機廣播誤差",
                efbt="三因子 + 較嚴格門檻 + 較長平均", rnd="隨機換線", rh="獎勵調節 Hebbian（R-STDP）",
                hb="Hebbian（STDP）", soma="細胞體／學習方式", rate="放電率",
                s_grad="LIF，代理梯度換線", s_efb="LIF，三因子局部換線", s_fix="LIF，固定二值接線",
                s_lw="LIF，固定稀疏接線 + 實數權重", a_grad="ANN 細胞體（GELU），反向傳播換線（第一部分）")}[LANG]

print(f"### Stage 1\n\n| {T['fit']} | {T['local']} | {T['res']} |\n|---|---|---|")
for lab, p, loc in [(T["grad"], "e7_S_ours", T["no"]), (T["none"], "e7_S_binfixed", "–"), (T["efb"], "e10_S_efb", T["yes"]),
                    (T["efbt"], "e12_S_efb_m1_b998", T["yes"]), (T["rnd"], "e10_S_random", "–"), (T["rh"], "e10_S_rhebb", T["yes"]),
                    (T["hb"], "e10_S_hebb", T["yes"])]:
    print(f"| {lab} | {loc} | {fmt(p)} |")
print(f"\n### Stage 2\n\n| {T['soma']} | {T['res']} | {T['rate']} |\n|---|---|---|")
for lab, p in [(T["a_grad"], "e7_S_ours"), (T["s_grad"], "e11_S_spk_grad"), (T["s_efb"], "e11_S_spk_efb"),
               (T["s_fix"], "e11_S_spk_fixed"), (T["s_lw"], "e11_S_spk_learnw")]:
    print(f"| {lab} | {fmt(p)} | {rate(p) if 'spk' in p else '–'} |")
print("\n### Energy (FFN only, per token, 45 nm)\n")
print(energy.table())

# ---- Stage 3: number of time steps T (direction B) ----
H3 = {"en": ("T", "wiring (surrogate-gradient rewiring)", "real weights (fixed sparse graph)", "wiring advantage", "spike rate (wiring / weights)"),
      "zh": ("T", "學接線（代理梯度換線）", "學實數權重（固定稀疏圖）", "接線優勢", "放電率（接線／權重）")}[LANG]
print(f"\n### Stage 3\n\n| {' | '.join(H3)} |\n|---|---|---|---|---|")
for t in (1, 2, 4, 8, 16):
    g, w = (f"e11_S_spk_grad", "e11_S_spk_learnw") if t == 4 else (f"e14_T{t}_grad", f"e14_T{t}_learnw")
    a, b = vals(g), vals(w)
    print(f"| {t} | {fmt(g)} | {fmt(w)} | {st.mean(b) - st.mean(a):+.3f} | {rate(g)} / {rate(w)} |")

# ---- Stage 4: fully spiking Transformer (direction C) ----
def lrates(prefix):
    rs = [json.load(open(f))["layer_rates"][-1] for f in glob.glob(f"results/{prefix}_s*.json")]
    return {k: st.mean(r[k] for r in rs) for k in rs[0]} if rs else {}
H4 = {"en": ("Attention", "FFN learning", "bits/byte", "attn-output spike rate"),
      "zh": ("Attention", "FFN 學習方式", "bits/byte", "attention 輸出放電率")}[LANG]
N4 = {"en": dict(sum="spiking, plain causal sum", dec="spiking, multi-scale decay", g="rewired binary wiring", w="real weights", f="fixed binary wiring"),
      "zh": dict(sum="脈衝，單純因果加總", dec="脈衝，多尺度衰減", g="換線二值接線", w="實數權重", f="固定二值接線")}[LANG]
print(f"\n### Stage 4\n\n| {' | '.join(H4)} |\n|---|---|---|---|")
for ak, pre in (("sum", "e15_full"), ("dec", "e17_decay")):
    for fk, suf in (("g", "grad"), ("w", "learnw"), ("f", "fixed")):
        p = f"{pre}_{suf}"
        if vals(p): print(f"| {N4[ak]} | {N4[fk]} | {fmt(p)} | {lrates(p).get('attn', float('nan')):.2f} |")
print(f"\n### {'Energy, whole blocks (projections + FFN), 45 nm' if LANG == 'en' else '能耗：整個 block（投影層 + FFN），45 nm'}\n")
print(energy.full_table())
