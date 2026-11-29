"""Per-token FFN energy estimate (45 nm, Horowitz 2014): E_AC = 0.9 pJ, E_MAC = 4.6 pJ.
Counts only the FFN (first layer + down-projection) of all layers; attention/embeddings are identical
across variants and omitted. Spiking: the first layer is computed once per token (constant input current),
the LIF soma costs one AC per neuron per time step, and each output spike triggers d ACs in the down-projection.
Usage: python snn/energy.py  -> prints a markdown table (enwik8 S configuration)."""
import glob, json, statistics as st, sys

E_AC, E_MAC = 0.9, 4.6


def spike_rate(prefix):
    v = [json.load(open(f))["curve"][-1].get("spike_rate") for f in glob.glob(f"results/{prefix}_s*.json")]
    v = [x for x in v if x is not None]
    return st.mean(v) if v else None


def ffn_energy(kind, d, H, k, L, rate=None, T=4):
    if kind == "dense":            n_mac, n_ac = d * H + H * d, 0
    elif kind == "sparse_real":    n_mac, n_ac = H * k + H * d, 0           # RigL / SET / static
    elif kind == "binary_ann":     n_mac, n_ac = H * d, H * k               # ±1 synapses = additions
    elif kind == "binary_spiking": n_mac, n_ac = 0, H * k + H * T + rate * T * H * d
    elif kind == "real_spiking":   n_mac, n_ac = H * k, H * T + rate * T * H * d       # real weights on first layer
    else: raise ValueError(kind)
    return L * n_mac, L * n_ac, L * (n_mac * E_MAC + n_ac * E_AC) / 1e3     # nJ per token


def table(d=128, L=2):
    rows = [("Dense FFN, squared (H=d)", "dense", dict(H=d, k=d)),
            ("RigL / SET, real weights (H=2d, k=d/2)", "sparse_real", dict(H=2 * d, k=d // 2)),
            ("Binary ±1 rewired, ANN soma (ours, Part I)", "binary_ann", dict(H=2 * d, k=d // 2))]
    r = spike_rate("e11_S_spk_grad")
    r2 = spike_rate("e11_S_spk_learnw")
    if r2 is not None:
        rows.append((f"Sparse real weights, LIF soma (T=4, rate {r2:.2f})", "real_spiking", dict(H=2 * d, k=d // 2, rate=r2)))
    if r is not None:
        rows.append((f"Binary ±1 rewired, LIF soma (T=4, rate {r:.2f})", "binary_spiking", dict(H=2 * d, k=d // 2, rate=r)))
    out = ["| FFN variant | MACs / token | ACs / token | energy / token (nJ) | vs dense |", "|---|---|---|---|---|"]
    base = ffn_energy("dense", d, d, d, L)[2]
    for lab, kind, kw in rows:
        mac, ac, e = ffn_energy(kind, d=d, L=L, **kw)
        out.append(f"| {lab} | {mac:,.0f} | {ac:,.0f} | {e:.1f} | {e / base:.2f}× |")
    return "\n".join(out)


if __name__ == "__main__":
    print(table())
