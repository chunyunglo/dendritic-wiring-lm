import json, glob, re, statistics as st, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
pre = sys.argv[1]
runs = {}
for f in sorted(glob.glob(f"results/{pre}_*.json")):
    d = json.load(open(f)); k = re.sub(r"_s\d+$", "", d["cfg"]["name"]); runs.setdefault(k, []).append(d)
for k, rs in runs.items():
    fin = [r["curve"][-1] for r in rs]
    keys = [x for x in fin[0] if x not in ("step", "phase", "train_bpc")]
    msg = "  ".join(f"{x}={st.mean(v[x] for v in fin):.3f}±{(st.pstdev([v[x] for v in fin])):.3f}" for x in keys)
    print(f"{k:22s} n={len(rs)} syn1={rs[0]['first_layer_synapses']:6d} params={rs[0]['trainable_params']:7d}  {msg}  t={rs[0]['time']:.0f}s")
