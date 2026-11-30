"""Clusterability criterion for choosing dendritic branch length (direction A).

Argument. With squared branches b(z) = z^2 - 1 and standardised inputs, a branch with k signed synapses
s has E[b] = a - 1, where a = s^T C s / k (branch alignment) and a - 1 = (k-1) * rho_bar (mean signed
pairwise correlation inside the branch). The soma averages the m branches of a neuron, so with a fixed
synapse budget s = m*k the per-neuron signal is governed by
        B(k) = max over branches of size k of (a - 1) = (k - 1) * rho*(k),
where rho*(k) is the best mean pairwise correlation achievable among k inputs: the *clusterability curve*
of the data's FFN-input correlation matrix C. Prediction: the loss ranking over m = s/k follows B(s/m),
in contrast to the capacity criterion B_N(m) of Poirazi & Mel (2001) used by Roy & Basu, which peaks at
m=16 for d=128, s=64. B is computed *before* training any dendritic model, from a dense reference model.

rho*(k) is estimated greedily: from every seed input, repeatedly add the input (with the sign) that most
increases s^T C s; average over seeds.  Usage: python theory/clusterability.py
"""
import json, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dsp

CORPORA = {"prose": "data/prose.txt", "code": "data/code.txt", "enwik8": "data/enwik8.txt"}


def ffn_input_corr(model, data, ctx, layer, n=8):
    acts = []
    h = model.blocks[layer].ln2.register_forward_hook(lambda m, i, o: acts.append(o.reshape(-1, o.shape[-1]).float()))
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for _ in range(n):
            x, _ = dsp.batch(data, 64, ctx, "cpu", g); model(x)
    h.remove(); X = torch.cat(acts); X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    return (X.T @ X) / len(X)


def greedy_B(C, kmax=64):
    """B(k) = s^T C s / k - 1 for greedy signed clusters grown from every seed; returns mean over seeds."""
    d = C.shape[0]; S = torch.zeros(d, d); S[torch.arange(d), torch.arange(d)] = 1.0     # one cluster per seed
    used = torch.eye(d, dtype=torch.bool); B = [0.0]
    for k in range(2, kmax + 1):
        c = S @ C                                                          # (seed, d): s^T C_j for each candidate
        gain = c.abs().masked_fill(used, -1)
        j = gain.argmax(1); sgn = torch.sign(c[torch.arange(d), j])
        S[torch.arange(d), j] = sgn; used[torch.arange(d), j] = True
        a = ((S @ C) * S).sum(1) / k
        B.append((a - 1).mean().item())
    return B                                                               # index k-1 -> B(k)


def main():
    out = {}
    for name, path in CORPORA.items():
        f = f"results/e13_dense_{name}_s0_model.pt"
        cfg = {**dsp.BASE, **json.load(open(f"results/e13_dense_{name}_s0.json"))["cfg"]}
        cfg.pop("compile", None)
        model = dsp.LM(cfg); sd = torch.load(f, map_location="cpu")
        model.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in sd.items()}); model.eval()
        _, val = dsp.load(path)
        Bs = [greedy_B(ffn_input_corr(model, val, cfg["ctx"], L)) for L in range(cfg["L"])]
        B = [sum(b[i] for b in Bs) / len(Bs) for i in range(64)]
        pred = {m: B[64 // m - 1] for m in (1, 2, 4, 8, 16)}
        out[name] = dict(B=B, pred=pred)
        print(name, "B(k) for k=64,32,16,8,4:", [round(pred[m], 3) for m in (1, 2, 4, 8, 16)],
              "-> predicted best m =", max(pred, key=pred.get))
    json.dump(out, open("results/clusterability.json", "w"), indent=1)


if __name__ == "__main__":
    main()
