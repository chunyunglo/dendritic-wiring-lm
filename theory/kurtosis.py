"""Mechanism check for R5: does averaging m squared branches make the soma input less heavy-tailed (less selective)?
For each saved prose model (rewired and fixed wiring, m = 1, 4, 8, 16) we record, per FFN neuron over validation tokens:
excess kurtosis of the soma input u (= mean of the m branch outputs), excess kurtosis of single branch outputs,
and the mean pairwise correlation between the branches of a neuron. Usage: python theory/kurtosis.py"""
import glob, json, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dsp


def kurt(x):                       # excess kurtosis along dim 0
    x = x - x.mean(0); v = (x ** 2).mean(0)
    return (x ** 4).mean(0) / v.clamp_min(1e-12) ** 2 - 3


def stats(model, data, ctx, acc):
    rec = []
    def hook(mod, inp, out):
        x = inp[0].detach().reshape(-1, mod.d).float()
        z = (x @ mod.build_W().float()) / mod.k ** 0.5; b = z * z - 1
        rec.append(b)
    hs = [blk.ffn.register_forward_hook(hook) for blk in model.blocks]
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for _ in range(4):
            x, _ = dsp.batch(data, 64, ctx, "cpu", g); rec.clear(); model(x)
            for L, b in enumerate(rec): acc.setdefault(L, []).append(b)
    for h in hs: h.remove()


out = {}
for kind in ("rw", "static"):
    for m in (1, 4, 8, 16):
        res = []
        for f in sorted(glob.glob(f"results/e4_m{m}_{kind}_s*_model.pt")):
            cfg = {**dsp.BASE, **json.load(open(f.replace("_model.pt", ".json")))["cfg"]}; cfg.pop("compile", None)
            model = dsp.LM(cfg); sd = torch.load(f, map_location="cpu")
            model.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in sd.items()}, strict=False); model.eval()
            _, val = dsp.load("data/prose.txt")
            acc = {}; stats(model, val, cfg["ctx"], acc)
            for L, bs in acc.items():
                b = torch.cat(bs)                                   # (N, H*m)
                H = b.shape[1] // m; bb = b.view(-1, H, m)
                u = bb.mean(-1)
                ku, kb = kurt(u).median().item(), kurt(b).median().item()
                if m > 1:
                    c = torch.stack([torch.corrcoef(bb[:, h, :].T)[torch.triu_indices(m, m, 1).unbind()].mean() for h in range(0, H, 4)])
                    rho = c.nanmean().item()
                else: rho = float("nan")
                res.append((ku, kb, rho))
        if res:
            r = [sum(x[i] for x in res) / len(res) for i in range(3)]
            out[f"{kind}_m{m}"] = dict(kurt_soma=r[0], kurt_branch=r[1], branch_corr=r[2], n=len(res))
            print(kind, m, {k: round(v, 3) for k, v in zip(("kurt_soma", "kurt_branch", "branch_corr"), r)}, f"(layers x seeds = {len(res)})")
json.dump(out, open("results/kurtosis.json", "w"), indent=1)
