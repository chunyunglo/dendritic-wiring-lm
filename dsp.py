"""
Dendritic Structural-Plasticity (DSP) Transformer.

Ports the core ideas of Roy & Basu (2015, arXiv:1512.01314) into a character-level
language model:
  * neurons with m nonlinear dendritic branches, k synapses per branch (NNLD)
  * synapses carry NO trainable weight: each is a (input index, sign) pair, weight ±1,
    multiplicity allowed (low-resolution integer weights, as in the paper)
  * learning in that layer happens only by rewiring (STDP-NRW analogue): a per-synapse
    fitness is accumulated online, the worst synapse on a branch is swapped for the best
    of n_R randomly sampled "silent" candidate inputs.
The fitness is the gradient of the loss w.r.t. a virtual weight at (input, branch),
i.e. presynaptic activity x postsynaptic error — the rate-based analogue of the
paper's pre-trace x post-spike correlation coefficient.
"""
import argparse, json, math, os, time
import torch, torch.nn as nn, torch.nn.functional as F

VOCAB = [chr(i) for i in range(32, 127)] + ["\n"]
STOI = {c: i for i, c in enumerate(VOCAB)}


def load(path):
    s = open(path).read()
    t = torch.tensor([STOI.get(c, 0) for c in s], dtype=torch.long)
    n = int(0.9 * len(t))
    return t[:n], t[n:]


# ---------------------------------------------------------------- FFN variants
class DenseFFN(nn.Module):
    def __init__(s, d, H):
        super().__init__(); s.up = nn.Linear(d, H); s.down = nn.Linear(H, d)
    def forward(s, x): return s.down(F.gelu(s.up(x)))
    def n_first_layer(s): return s.up.weight.numel()


class DenseSqFFN(nn.Module):
    """Control: all-to-all real weights with the SAME squared-branch soma (= dendritic m=1, k=d, learned w)."""
    def __init__(s, d, H):
        super().__init__(); s.up = nn.Linear(d, H, bias=False); nn.init.normal_(s.up.weight, std=d ** -0.5)
        s.gain = nn.Parameter(torch.ones(H) * 0.5); s.bias = nn.Parameter(torch.zeros(H)); s.down = nn.Linear(H, d)
    def forward(s, x):
        z = s.up(x); return s.down(F.gelu(s.gain * (z * z - 1.0) + s.bias))
    def n_first_layer(s): return s.up.weight.numel()


class DendriticFFN(nn.Module):
    """H neurons x m branches x k binary synapses, then dense down-projection."""
    def __init__(s, d, H, m, k, branch="square", learn_w=False, seed=0):
        super().__init__()
        s.d, s.H, s.m, s.k, s.branch, s.learn_w = d, H, m, k, branch, learn_w
        g = torch.Generator().manual_seed(seed)
        B = H * m
        s.register_buffer("idx", torch.randint(0, d, (B, k), generator=g))
        s.register_buffer("sgn", torch.randint(0, 2, (B, k), generator=g).float() * 2 - 1)
        s.register_buffer("col", torch.arange(B).unsqueeze(1).expand(B, k).contiguous())
        s.register_buffer("G", torch.zeros(d, B))          # fitness accumulator
        s.register_buffer("age", torch.zeros(B, k))         # steps since synapse formed
        s.register_buffer("cons", torch.zeros(B, k))        # consolidation score
        if learn_w:  # control: real-valued weights on the same (fixed) wiring
            s.w = nn.Parameter(s.sgn.clone())
        s.gain = nn.Parameter(torch.ones(H) * (0.5 if branch == "square" else 1.0))
        s.bias = nn.Parameter(torch.zeros(H))
        s.down = nn.Linear(H, d)
        s.W = None

    def build_W(s):
        vals = s.w if s.learn_w else s.sgn
        W = torch.zeros(s.d, s.H * s.m, device=s.idx.device, dtype=vals.dtype)
        return W.index_put((s.idx.reshape(-1), s.col.reshape(-1)), vals.reshape(-1), accumulate=True)

    def forward(s, x):
        W = s.build_W()
        if s.training and not s.learn_w:
            W.requires_grad_(True); W.retain_grad(); s.W = W
        z = (x @ W) / math.sqrt(s.k)                              # (.., H*m) branch input
        if s.branch == "square": b = z * z - 1.0                   # b(z)=z^2/x_thr, x_thr=E[z^2]=1
        elif s.branch == "relu": b = F.relu(z)
        else: b = z                                                # linear = point neuron
        u = b.view(*b.shape[:-1], s.H, s.m).mean(-1)               # soma sums branches
        return s.down(F.gelu(s.gain * u + s.bias))

    def n_first_layer(s): return s.idx.numel()

    @torch.no_grad()
    def accumulate(s, beta):
        if s.W is not None and s.W.grad is not None:
            s.G.mul_(beta).add_(s.W.grad, alpha=1 - beta)
        s.W = None; s.age += 1

    @torch.no_grad()
    def rewire(s, n_R=16, consolidate=0.0, margin=0.0):
        """STDP-NRW analogue: per branch, swap worst synapse with best silent candidate."""
        B, k, d = s.H * s.m, s.k, s.d
        Gs = s.G.t()                                               # (B, d)
        # first-order loss change if synapse p is removed: dL = -s_p * G[i_p, j]
        f = -s.sgn * Gs.gather(1, s.idx)                           # fitness (B,k); high = useful
        f_eff = f + consolidate * s.cons * Gs.abs().mean()         # consolidated synapses resist pruning
        # paper-faithful: ONE tagged synapse s_min per neuron (over its m*k synapses)
        H, m = s.H, s.m
        wflat = f_eff.view(H, m * k).argmin(1)                     # (H,)
        wb = torch.arange(H, device=s.idx.device) * m + wflat // k # branch of s_min
        wp = wflat % k
        cand = torch.randint(0, d, (H, n_R), device=s.idx.device)  # silent synapses R_q on that branch
        gc = Gs[wb].gather(1, cand)
        best = gc.abs().argmax(1)
        best_i = cand.gather(1, best[:, None]).squeeze(1)
        best_gain = gc.abs().gather(1, best[:, None]).squeeze(1)   # dL_add = -|G|
        best_sgn = -torch.sign(gc.gather(1, best[:, None]).squeeze(1))
        swap = (best_gain - f_eff[wb, wp]) > margin * Gs.abs().mean()
        sel = swap.nonzero().squeeze(1); rows = wb[sel]; cols = wp[sel]; swap_i = best_i[sel]; swap_s = best_sgn[sel]
        s.idx[rows, cols] = swap_i; s.sgn[rows, cols] = swap_s
        s.age[rows, cols] = 0
        s.cons.mul_(0.99).add_(f.clamp(min=0) / (Gs.abs().mean() + 1e-12), alpha=0.01)
        s.cons[rows, cols] = 0
        return swap.float().mean().item()


# ---------------------------------------------------------------- transformer
class Block(nn.Module):
    def __init__(s, d, nh, ffn):
        super().__init__(); s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.attn = nn.MultiheadAttention(d, nh, batch_first=True); s.ffn = ffn
    def forward(s, x, mask):
        h = s.ln1(x); x = x + s.attn(h, h, h, attn_mask=mask, need_weights=False)[0]
        return x + s.ffn(s.ln2(x))


class LM(nn.Module):
    def __init__(s, cfg):
        super().__init__(); d = cfg["d"]; s.ctx = cfg["ctx"]
        s.tok = nn.Embedding(len(VOCAB), d); s.pos = nn.Embedding(cfg["ctx"], d)
        def mk(l):
            if cfg["ffn"] == "dense": return DenseFFN(d, cfg["H"])
            if cfg["ffn"] == "dense_sq": return DenseSqFFN(d, cfg["H"])
            return DendriticFFN(d, cfg["H"], cfg["m"], cfg["k"], cfg["branch"],
                                cfg.get("learn_w", False), seed=cfg["seed"] * 100 + l)
        s.blocks = nn.ModuleList([Block(d, cfg["nh"], mk(l)) for l in range(cfg["L"])])
        s.lnf = nn.LayerNorm(d); s.head = nn.Linear(d, len(VOCAB))
        s.register_buffer("mask", torch.triu(torch.ones(s.ctx, s.ctx, dtype=torch.bool), 1))
    def forward(s, x):
        T = x.shape[1]; h = s.tok(x) + s.pos(torch.arange(T, device=x.device))
        for b in s.blocks: h = b(h, s.mask[:T, :T])
        return s.head(s.lnf(h))
    def dendritic(s): return [b.ffn for b in s.blocks if isinstance(b.ffn, DendriticFFN) and not b.ffn.learn_w]


def batch(data, bs, ctx, dev, g):
    ix = torch.randint(0, len(data) - ctx - 1, (bs,), generator=g)
    x = torch.stack([data[i:i + ctx] for i in ix]); y = torch.stack([data[i + 1:i + ctx + 1] for i in ix])
    return x.to(dev), y.to(dev)


@torch.no_grad()
def evaluate(model, data, ctx, dev, n=40, bs=64):
    model.eval(); g = torch.Generator().manual_seed(1234); tot = 0
    for _ in range(n):
        x, y = batch(data, bs, ctx, dev, g)
        tot += F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
    model.train(); return tot / n / math.log(2)   # bits per char


def run(cfg):
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(cfg["seed"])
    phases = cfg["phases"]  # list of (corpus, steps)
    corpora = {c: load(f"data/{c}.txt") for c in {p[0] for p in phases} | set(cfg.get("eval_on", []))}
    model = LM(cfg).to(dev)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"], weight_decay=0.01)
    g = torch.Generator().manual_seed(cfg["seed"])
    log = {"cfg": cfg, "curve": [], "swap": []}
    first = sum(f.n_first_layer() for f in [b.ffn for b in model.blocks])
    log["first_layer_synapses"] = first
    log["trainable_params"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    step, t0 = 0, time.time(); total = sum(p[1] for p in phases)
    for corpus, nsteps in phases:
        tr = corpora[corpus][0]
        for _ in range(nsteps):
            lr = cfg["lr"] * min(1, (step + 1) / 200) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * step / total))) if cfg.get("cosine", True) else cfg["lr"] * min(1, (step + 1) / 200)
            for pg in opt.param_groups: pg["lr"] = lr
            x, y = batch(tr, cfg["bs"], cfg["ctx"], dev, g)
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            for f in model.dendritic(): f.accumulate(cfg["beta"])
            if cfg["rewire"] and step % cfg["R"] == 0 and step > 0 and step < cfg.get("rw_stop", 1.0) * total:
                rates = [f.rewire(cfg["nR"], cfg.get("consolidate", 0.0), cfg.get("margin", 0.0)) for f in model.dendritic()]
                if rates: log["swap"].append((step, sum(rates) / len(rates)))
            step += 1
            if step % cfg["eval_every"] == 0 or step == total:
                ev = {c: evaluate(model, corpora[c][1], cfg["ctx"], dev) for c in cfg.get("eval_on", [corpus])}
                log["curve"].append({"step": step, "phase": corpus, "train_bpc": loss.item() / math.log(2), **ev})
                print(cfg["name"], step, {k: round(v, 3) for k, v in ev.items()}, f"{time.time()-t0:.0f}s", flush=True)
    log["time"] = time.time() - t0
    if cfg.get("save_model"): torch.save(model.state_dict(), f"results/{cfg['name']}_model.pt")
    if model.dendritic():
        f = model.dendritic()[0]
        # structure statistics: input multiplicity & how many distinct inputs a branch uses
        uniq = torch.tensor([len(set(r.tolist())) for r in f.idx.cpu()]).float()
        log["branch_unique_inputs_mean"] = uniq.mean().item()
        torch.save({"idx": f.idx.cpu(), "sgn": f.sgn.cpu()}, f"results/{cfg['name']}_wiring.pt")
    return log


BASE = dict(d=128, nh=4, L=2, ctx=64, bs=64, lr=3e-3, H=256, m=8, k=8, branch="square",
            ffn="dendritic", rewire=True, R=10, nR=16, beta=0.95, seed=0, eval_every=250,
            phases=[["prose", 2000]], eval_on=["prose"])

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--cfg", required=True); a = ap.parse_args()
    cfg = {**BASE, **json.loads(a.cfg)}
    os.makedirs("results", exist_ok=True)
    out = run(cfg); json.dump(out, open(f"results/{cfg['name']}.json", "w"))
