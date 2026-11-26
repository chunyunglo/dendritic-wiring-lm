"""Mechanism analysis: does rewiring cluster co-active, sign-aligned inputs onto the same branch?
alignment a_j = s_j^T C s_j / k  (= Var(z_j) for standardized inputs; 1 for independent inputs).
Controls: (i) shuffle synapses across branches *within* each neuron (keeps the neuron's input set),
(ii) random rewiring of the same neuron (fresh random wiring)."""
import glob, json, re, sys, torch
import os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dsp

dev = "cpu"
_, val = dsp.load("data/prose.txt")


def ffn_inputs(model, layer):
    acts = []
    h = model.blocks[layer].ln2.register_forward_hook(lambda m, i, o: acts.append(o.reshape(-1, o.shape[-1])))
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for _ in range(8):
            x, _ = dsp.batch(val, 64, model.ctx, dev, g); model(x)
    h.remove(); X = torch.cat(acts)
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    return (X.T @ X) / len(X)


def alignment(C, idx, sgn):
    k = idx.shape[1]
    S = torch.zeros(idx.shape[0], C.shape[0]).index_put_((torch.arange(idx.shape[0])[:, None].expand_as(idx), idx), sgn, accumulate=True)
    return ((S @ C) * S).sum(1) / k


out = {}
for f in sorted(glob.glob("results/e4_*_model.pt")):
    name = re.sub(r"_model\.pt$", "", f.split("/")[-1])
    cfg = {**dsp.BASE, **json.load(open(f"results/{name}.json"))["cfg"]}
    model = dsp.LM(cfg); model.load_state_dict(torch.load(f, map_location=dev)); model.eval()
    res = []
    for L, blk in enumerate(model.blocks):
        ffn = blk.ffn; C = ffn_inputs(model, L)
        a = alignment(C, ffn.idx, ffn.sgn)
        H, m, k = ffn.H, ffn.m, ffn.k
        g = torch.Generator().manual_seed(1)
        perm = torch.stack([torch.randperm(m * k, generator=g) for _ in range(H)])          # within-neuron shuffle
        idx_s = ffn.idx.view(H, m * k).gather(1, perm).view(H * m, k)
        sgn_s = ffn.sgn.view(H, m * k).gather(1, perm).view(H * m, k)
        a_shuf = alignment(C, idx_s, sgn_s)
        idx_r = torch.randint(0, C.shape[0], ffn.idx.shape, generator=g)
        sgn_r = torch.randint(0, 2, ffn.idx.shape, generator=g).float() * 2 - 1
        a_rand = alignment(C, idx_r, sgn_r)
        res.append(dict(layer=L, align=a.mean().item(), align_shuffled=a_shuf.mean().item(), align_random=a_rand.mean().item(),
                        uniq=float(sum(len(set(r.tolist())) for r in ffn.idx) / ffn.idx.shape[0])))
    out[name] = res
    print(name, " | ".join(f"L{r['layer']}: a={r['align']:.2f} shuf={r['align_shuffled']:.2f} rand={r['align_random']:.2f} uniq={r['uniq']:.1f}" for r in res), flush=True)
json.dump(out, open("results/mechanism.json", "w"), indent=1)
