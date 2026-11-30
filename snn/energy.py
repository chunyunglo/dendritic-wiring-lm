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


def layer_rates(prefix):
    rs = [json.load(open(f))["layer_rates"][-1] for f in glob.glob(f"results/{prefix}_s*.json")]
    return {k: st.mean(r[k] for r in rs) for k in rs[0]} if rs else None


def block_energy(d=128, H=256, k=64, L=2, T=4, rates=None, ffn_rate=None):
    """Projections (q,k,v,o) + FFN of every block, per token. ANN reference: real MACs everywhere
    (4d^2 projections, dense FFN H=d). Fully spiking: every projection is driven by ternary spikes over T steps,
    so it costs (spike rate) * T * fan-out ACs; the dendritic first layer is driven by input spikes the same way.
    Attention scores (q.k, A.v) and embeddings/head are excluded (see text)."""
    if rates is None:
        mac = L * (4 * d * d + 2 * d * d); return mac, 0, mac * E_MAC / 1e3
    r = rates
    ac = (3 * r["in"] + r["attn"]) * T * d * d + r["ffn_in"] * T * H * k + H * T + ffn_rate * T * H * d
    return 0, L * ac, L * ac * E_AC / 1e3


def full_table():
    rows = [("ANN reference: real attention projections + dense FFN (H=d)", None, None)]
    for lab, p in (("Fully spiking, decayed attention, rewired binary FFN", "e17_decay_grad"),
                   ("Fully spiking, decayed attention, fixed binary FFN", "e17_decay_fixed")):
        lr = layer_rates(p); fr = spike_rate(p)
        if lr: rows.append((lab, lr, fr))
    out = ["| model (projections + FFN, 2 layers) | MACs / token | ACs / token | energy / token (nJ) | vs ANN |", "|---|---|---|---|---|"]
    base = block_energy()[2]
    for lab, lr, fr in rows:
        mac, ac, e = block_energy(rates=lr, ffn_rate=fr)
        out.append(f"| {lab} | {mac:,.0f} | {ac:,.0f} | {e:.1f} | {e / base:.2f}× |")
    return "\n".join(out)
