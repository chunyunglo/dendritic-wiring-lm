"""Regenerate snn/README.md from snn/README.tmpl.md and results/*.json."""
import glob, json, statistics as st, subprocess, sys
py = sys.executable
tab = {l: subprocess.run([py, "snn/report.py", l], capture_output=True, text=True, check=True).stdout.strip() for l in ("en", "zh")}
v = [json.load(open(f))["curve"][-1]["enwik8"] for f in glob.glob("results/e12_S_efb_m1_b998_s*.json")]
e = f"{st.mean(v):.3f}" + (f" ± {st.stdev(v):.3f}" if len(v) > 1 else "") + f", n={len(v)}"
s = open("snn/README.tmpl.md").read().replace("{tables_en}", tab["en"]).replace("{tables_zh}", tab["zh"])
s = s.replace("{efbt_en}", e).replace("{efbt_zh}", e)
open("snn/README.md", "w").write(s); print("wrote snn/README.md")
