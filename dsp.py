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
    if path.endswith("enwik8.txt"):   # standard byte-level split: 90M train / 5M valid / 5M test
        import numpy as np
        mm = np.memmap("data/enwik8_dl/enwik8", dtype=np.uint8, mode="r")
        return torch.from_numpy(np.array(mm[:90_000_000])), torch.from_numpy(np.array(mm[90_000_000:95_000_000]))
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


class SpikeFn(torch.autograd.Function):
    """Heaviside spike with fast-sigmoid surrogate gradient (Zenke & Ganguli 2018)."""
    @staticmethod
    def forward(ctx, v):
        ctx.save_for_backward(v); return (v > 0).to(v.dtype)
    @staticmethod
    def backward(ctx, g):
        v, = ctx.saved_tensors; return g / (1 + SURR_A * v.abs()) ** 2


SURR_A = 5.0


def surr_grad(v): return 1.0 / (1 + SURR_A * v.abs()) ** 2


def lif(I, T, lam):
    """Leaky integrate-and-fire soma, constant input current I for T steps, soft reset, threshold 1.
    Returns firing rate (mean spikes), mean pseudo-derivative (for local rules) and spike count."""
    v = torch.zeros_like(I); r = 0; psi = 0
    for _ in range(T):
        v = lam * v + I
        sp = SpikeFn.apply(v - 1.0)
        psi = psi + surr_grad(v.detach() - 1.0)
        v = v - sp                                                  # soft reset
        r = r + sp
    return r / T, psi / T


def lif_seq(I, lam):
    """Bipolar (ternary) LIF over a time-major input current I (T, ...): spike +1 if v>1, -1 if v<-1,
    soft reset; ternary spikes keep the sign information (cf. SpikeLM) and stay accumulate-only."""
    v = torch.zeros_like(I[0]); out = []
    for t in range(I.shape[0]):
        v = lam * v + I[t]
        sp = SpikeFn.apply(v - 1.0) - SpikeFn.apply(-v - 1.0)
        v = v - sp; out.append(sp)
    return torch.stack(out)


class DendriticFFN(nn.Module):
    """H neurons x m branches x k binary synapses, then dense down-projection."""
    def __init__(s, d, H, m, k, branch="square", learn_w=False, seed=0, fitness="grad", V=96, spiking=None, whiten=False, pool="mean"):
        super().__init__(); s.pool = pool                          # how the soma combines branches: mean (default) | max
        s.whiten = whiten                                          # ZCA-whiten the FFN input (removes input correlations)
        if whiten:
            s.register_buffer("w_mu", torch.zeros(d)); s.register_buffer("w_cov", torch.eye(d))
            s.register_buffer("w_Z", torch.eye(d)); s.w_n = 0
        s.spiking = spiking                                        # None or dict(T=..., lam=...)
        s.spike_rate = None
        s.d, s.H, s.m, s.k, s.branch, s.learn_w, s.fitness = d, H, m, k, branch, learn_w, fitness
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
        s.W = None; s.cache = None; s.Lbar = None
        if fitness == "efb":   # fixed random broadcast feedback from output error to neurons (random e-prop / DFA)
            s.register_buffer("Bfb", torch.randn(V, H, generator=g) / math.sqrt(V))

    def build_W(s):
        vals = s.w if s.learn_w else s.sgn
        W = torch.zeros(s.d, s.H * s.m, device=s.idx.device, dtype=vals.dtype)
        return W.index_put((s.idx.reshape(-1), s.col.reshape(-1)), vals.reshape(-1), accumulate=True)

    def forward(s, x, time_major=False):
        W = s.build_W()
        if s.training and not s.learn_w and s.fitness == "grad":
            W.requires_grad_(True); W.retain_grad(); s.W = W
        if s.whiten:
            if s.training:
                with torch.no_grad():
                    xf = x.detach().reshape(-1, s.d).float(); mu = xf.mean(0); xc = xf - mu
                    s.w_mu.mul_(0.99).add_(mu, alpha=0.01); s.w_cov.mul_(0.99).add_(xc.t() @ xc / len(xc), alpha=0.01)
                    s.w_n += 1
                    if s.w_n % 25 == 1:                                 # refresh ZCA matrix C^{-1/2} (on CPU)
                        ev, U = torch.linalg.eigh(s.w_cov.cpu().double() + 1e-3 * torch.eye(s.d, dtype=torch.float64))
                        s.w_Z.copy_((U @ torch.diag(ev.clamp(min=1e-3) ** -0.5) @ U.t()).float().to(s.w_Z.device))
            x = (x - s.w_mu) @ s.w_Z
        if time_major:                                              # fully spiking path: x = ternary spikes (T, ..., d)
            z = (x @ W) / math.sqrt(s.k * 0.25)                     # x_thr matched to a ~25% spike density
            b = z * z - 1.0 if s.branch == "square" else z
            pre = s.gain * b.view(*b.shape[:-1], s.H, s.m).mean(-1) + s.bias
            sp = lif_seq(pre, s.spiking["lam"])                     # LIF soma integrates across the T steps
            s.spike_rate = sp.detach().abs().mean()
            return s.down(sp)                                        # (T, ..., d): spike-driven down-projection
        z = (x @ W) / math.sqrt(s.k)                              # (.., H*m) branch input
        if s.branch == "square": b = z * z - 1.0                   # b(z)=z^2/x_thr, x_thr=E[z^2]=1
        elif s.branch == "relu": b = F.relu(z)
        else: b = z                                                # linear = point neuron
        bb = b.view(*b.shape[:-1], s.H, s.m)
        u = bb.amax(-1) if s.pool == "max" else bb.mean(-1)        # soma combines branches
        s.u_last = u
        pre = s.gain * u + s.bias
        if s.spiking:                                               # LIF soma: output = spike rate over T steps
            y, psi = lif(pre, s.spiking["T"], s.spiking["lam"])
            s.spike_rate = y.detach().mean()
        else:
            y = F.gelu(pre); psi = None
        if s.training and not s.learn_w and s.fitness != "grad":   # local signals only (no backprop into fitness)
            s.cache = (x.detach().reshape(-1, s.d), z.detach().reshape(-1, s.H * s.m),
                       pre.detach().reshape(-1, s.H), y.detach().reshape(-1, s.H),
                       None if psi is None else psi.detach().reshape(-1, s.H))
        return s.down(y)

    def n_first_layer(s): return s.idx.numel()

    @torch.no_grad()
    def accumulate(s, beta, err=None, loss=None):
        """Update fitness G (sign convention of dL/dW: good synapse p has -s_p*G[i_p,j] > 0).
        grad  : backprop gradient of a virtual weight (pre x backpropagated post error)
        hebb  : -cov(pre, post soma rate)                 two-factor, unsupervised (STDP analogue)
        rhebb : -(Lbar - L) * cov(pre, post)              reward-modulated Hebbian (R-STDP analogue)
        efb   : pre x [local branch/soma derivative x fixed random projection of the output error]
                (three-factor; third factor = broadcast error, as in random e-prop / DFA)
        random: random fitness (control: uninformed rewiring)"""
        new = None
        if s.fitness == "grad":
            if s.W is not None and s.W.grad is not None: new = s.W.grad
        elif s.fitness == "random":
            new = torch.randn_like(s.G)
        elif s.cache is not None:
            x, z, pre, y, psi = s.cache; N = x.shape[0]
            if s.fitness in ("hebb", "rhebb"):
                post = (y - y.mean(0)).repeat_interleave(s.m, dim=1)
                new = -(x.t() @ post) / N
                if s.fitness == "rhebb":
                    L = float(loss); s.Lbar = L if s.Lbar is None else 0.99 * s.Lbar + 0.01 * L
                    new = new * (s.Lbar - L) * 100.0
            elif s.fitness == "efb" and err is not None:
                if psi is not None: deriv = psi                                     # LIF pseudo-derivative (e-prop style)
                else:
                    c = 0.5 * (1 + torch.erf(pre / math.sqrt(2))); phi = torch.exp(-0.5 * pre * pre) / math.sqrt(2 * math.pi)
                    deriv = c + pre * phi
                post = (err @ s.Bfb) * deriv * s.gain                              # neuron-local derivative x broadcast error
                dz = 2 * z if s.branch == "square" else torch.ones_like(z)
                new = x.t() @ (post.repeat_interleave(s.m, dim=1) * dz) / (N * s.m * math.sqrt(s.k))
        if new is not None: s.G.mul_(beta).add_(new, alpha=1 - beta)
        s.W = None; s.cache = None; s.age += 1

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


class MaskedFFN(nn.Module):
    """External sparse-training baselines on the same budget as DendriticFFN(m=1):
    H neurons, fan-in k (constant per neuron), squared soma, 1/sqrt(k) scaling.
      mode='static'   : fixed random mask, real weights            (= sparse fixed, real w)
      mode='set'      : SET (Mocanu 2018)  drop smallest |w|, regrow at random
      mode='rigl'     : RigL (Evci 2020)   drop smallest |w|, regrow at largest |dense grad|
      mode='edgepopup': edge-popup / supermask (Ramanujan 2020): weights frozen random ±1,
                        learn a score per edge, keep top-k per neuron (straight-through)."""
    def __init__(s, d, H, k, mode, seed=0):
        super().__init__(); s.d, s.H, s.k, s.mode = d, H, k, mode
        g = torch.Generator().manual_seed(seed)
        sgn = torch.randint(0, 2, (d, H), generator=g).float() * 2 - 1
        M = torch.zeros(d, H)
        for j in range(H): M[torch.randperm(d, generator=g)[:k], j] = 1
        s.register_buffer("M", M)
        if mode == "edgepopup":
            s.register_buffer("Wf", sgn)
            s.score = nn.Parameter(torch.empty(d, H).uniform_(-1, 1, generator=g) * d ** -0.5)
        else:
            s.w = nn.Parameter(sgn * M)
        s.gain = nn.Parameter(torch.ones(H) * 0.5); s.bias = nn.Parameter(torch.zeros(H)); s.down = nn.Linear(H, d)
        s.Weff = None

    def eff(s):
        if s.mode == "edgepopup":
            thr = s.score.topk(s.k, dim=0).values[-1:]                             # per-neuron k-th largest
            hard = (s.score >= thr).float()
            m = hard + s.score - s.score.detach()                                  # straight-through
            return s.Wf * m
        return s.w * s.M

    def forward(s, x):
        W = s.eff()
        if s.training and s.mode == "rigl": W.retain_grad(); s.Weff = W
        z = (x @ W) / math.sqrt(s.k)
        return s.down(F.gelu(s.gain * (z * z - 1.0) + s.bias))

    def n_first_layer(s): return s.H * s.k

    @torch.no_grad()
    def accumulate(s, beta, **kw):
        if s.mode == "rigl" and s.Weff is not None and s.Weff.grad is not None:
            s.gdense = s.Weff.grad.clone()
        s.Weff = None

    @torch.no_grad()
    def rewire(s, frac):
        """Per-neuron drop/grow of n = frac*k connections (fan-in stays k)."""
        if s.mode not in ("set", "rigl"): return 0.0
        n = max(1, int(round(frac * s.k)))
        a = torch.where(s.M.bool(), s.w.abs(), torch.full_like(s.w, float("inf")))
        drop = a.topk(n, dim=0, largest=False).indices                             # (n,H) smallest |w|
        if s.mode == "rigl":
            sc = getattr(s, "gdense", torch.rand_like(s.w)).abs()
        else:
            sc = torch.rand_like(s.w)
        sc = torch.where(s.M.bool(), torch.full_like(sc, -1.0), sc)                # only inactive edges
        grow = sc.topk(n, dim=0).indices
        cols = torch.arange(s.H, device=s.M.device).expand(n, -1)
        s.M[drop, cols] = 0; s.w[drop, cols] = 0
        s.M[grow, cols] = 1; s.w[grow, cols] = 0                                   # new edges start at 0
        return n / s.k


# ---------------------------------------------------------------- transformer
class SDPAttn(nn.Module):
    """Causal self-attention via fused scaled_dot_product_attention (faster on MPS)."""
    def __init__(s, d, nh): super().__init__(); s.nh = nh; s.qkv = nn.Linear(d, 3 * d); s.o = nn.Linear(d, d)
    def forward(s, h):
        B, T, D = h.shape; q, k, v = s.qkv(h).view(B, T, 3, s.nh, D // s.nh).permute(2, 0, 3, 1, 4)
        return s.o(F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D))


class SpikingBlock(nn.Module):
    """Fully spike-driven Transformer block (time-major, T steps). Every linear layer receives ternary spikes
    (accumulate-only); attention is softmax-free spiking self-attention (Spikformer-style) with a causal mask;
    the residual stream stays real-valued (membrane-shortcut style) and receives the T-step mean."""
    def __init__(s, d, nh, ffn, T, lam, norm=None):
        super().__init__(); s.nh, s.T, s.lam, s.norm = nh, T, lam, norm
        s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d); s.ffn = ffn
        s.q, s.k, s.v, s.o = (nn.Linear(d, d) for _ in range(4)); s.rates = {}
        s.real_attn = SDPAttn(d, nh) if norm == "real_attn" else None     # ablation: real softmax attention
    def enc(s, x): return lif_seq(x.unsqueeze(0).expand(s.T, *x.shape), s.lam)
    def forward(s, h, mask):
        T, (B, L, D) = s.T, h.shape; dh = D // s.nh
        if s.real_attn is not None:
            h = h + s.real_attn(s.ln1(h)); X2 = s.enc(s.ln2(h))
            h = h + s.ffn(X2, time_major=True).mean(0); s.rates = {"ffn_in": X2.detach().abs().mean()}
            return h
        X = s.enc(s.ln1(h))
        heads = lambda t: t.view(T, B, L, s.nh, dh).transpose(2, 3)
        q, k, v = (heads(lif_seq(f(X), s.lam)) for f in (s.q, s.k, s.v))
        A = (q @ k.transpose(-1, -2)) * (dh ** -0.5) * (~mask).to(q.dtype)     # softmax-free, causal
        if s.norm == "decay":         # multi-scale causal decay gamma_h^(i-j) per head (RetNet-style), no softmax
            g = 1 - 2.0 ** -torch.arange(1, s.nh + 1, device=A.device, dtype=A.dtype)          # 0.5, 0.75, 0.875, ...
            i = torch.arange(L, device=A.device, dtype=A.dtype); dist = (i[:, None] - i[None, :]).clamp(min=0)
            A = A * g.view(1, 1, -1, 1, 1) ** dist
        AV = A @ v
        if s.norm == "causal":        # causal mean instead of sum: keeps the attention current O(1) at every position
            AV = AV / torch.arange(1, L + 1, device=AV.device, dtype=AV.dtype).view(1, 1, 1, L, 1)
        Y = lif_seq(AV.transpose(2, 3).reshape(T, B, L, D), s.lam)
        h = h + s.o(Y).mean(0)
        X2 = s.enc(s.ln2(h))
        h = h + s.ffn(X2, time_major=True).mean(0)
        s.rates = {k_: t.detach().abs().mean() for k_, t in [("in", X), ("q", q), ("k", k), ("v", v), ("attn", Y), ("ffn_in", X2)]}
        return h


class Block(nn.Module):
    def __init__(s, d, nh, ffn, attn="mha"):
        super().__init__(); s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d); s.kind = attn
        s.attn = SDPAttn(d, nh) if attn == "sdpa" else nn.MultiheadAttention(d, nh, batch_first=True); s.ffn = ffn
    def forward(s, x, mask):
        h = s.ln1(x)
        x = x + (s.attn(h) if s.kind == "sdpa" else s.attn(h, h, h, attn_mask=mask, need_weights=False)[0])
        return x + s.ffn(s.ln2(x))


class LM(nn.Module):
    amp = None
    def __init__(s, cfg):
        super().__init__(); d = cfg["d"]; s.ctx = cfg["ctx"]
        V = cfg.get("V", len(VOCAB)); s.tok = nn.Embedding(V, d); s.pos = nn.Embedding(cfg["ctx"], d)
        def mk(l):
            if cfg["ffn"] == "dense": return DenseFFN(d, cfg["H"])
            if cfg["ffn"] == "dense_sq": return DenseSqFFN(d, cfg["H"])
            if cfg["ffn"] in ("static", "set", "rigl", "edgepopup"):
                return MaskedFFN(d, cfg["H"], cfg["k"], cfg["ffn"], seed=cfg["seed"] * 100 + l)
            return DendriticFFN(d, cfg["H"], cfg["m"], cfg["k"], cfg["branch"],
                                cfg.get("learn_w", False), seed=cfg["seed"] * 100 + l,
                                fitness=cfg.get("fitness", "grad"), V=cfg.get("V", len(VOCAB)),
                                spiking=cfg.get("spiking"), whiten=cfg.get("whiten", False),
                                pool=cfg.get("pool", "mean"))
        fs = cfg.get("full_spike")
        s.blocks = nn.ModuleList([SpikingBlock(d, cfg["nh"], mk(l), fs["T"], fs["lam"], fs.get("norm")) if fs else
                                  Block(d, cfg["nh"], mk(l), cfg.get("attn", "mha")) for l in range(cfg["L"])])
        s.lnf = nn.LayerNorm(d); s.head = nn.Linear(d, V)
        s.register_buffer("mask", torch.triu(torch.ones(s.ctx, s.ctx, dtype=torch.bool), 1))
    def forward(s, x):
        T = x.shape[1]; h = s.tok(x) + s.pos(torch.arange(T, device=x.device))
        for b in s.blocks: h = b(h, s.mask[:T, :T])
        return s.head(s.lnf(h))
    def dendritic(s): return [b.ffn for b in s.blocks if isinstance(b.ffn, DendriticFFN) and not b.ffn.learn_w]
    def masked(s): return [b.ffn for b in s.blocks if isinstance(b.ffn, MaskedFFN)]


def AMP(kind):
    """bf16 autocast on MPS when cfg['amp']=='bf16'; no-op otherwise."""
    return torch.autocast("mps", dtype=torch.bfloat16, enabled=kind == "bf16")


def batch(data, bs, ctx, dev, g):
    ix = torch.randint(0, len(data) - ctx - 1, (bs,), generator=g)
    w = data[ix[:, None] + torch.arange(ctx + 1)].long()      # vectorised gather
    return w[:, :-1].to(dev), w[:, 1:].to(dev)


@torch.no_grad()
def evaluate(model, data, ctx, dev, n=40, bs=64):
    model.eval(); g = torch.Generator().manual_seed(1234); tot = 0
    for _ in range(n):
        x, y = batch(data, bs, ctx, dev, g)
        with AMP(model.amp): out = model(x)
        tot += F.cross_entropy(out.flatten(0, 1).float(), y.flatten()).item()
    model.train(); return tot / n / math.log(2)   # bits per char


def run(cfg):
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(cfg["seed"])
    phases = cfg["phases"]  # list of (corpus, steps)
    corpora = {c: load(f"data/{c}.txt") for c in {p[0] for p in phases} | set(cfg.get("eval_on", []))}
    model = LM(cfg).to(dev); model.amp = cfg.get("amp", None)
    fwd = torch.compile(model) if cfg.get("compile") else model   # opt-in; ~25-30% faster on MPS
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
            with AMP(model.amp): out = fwd(x)
            loss = F.cross_entropy(out.flatten(0, 1).float(), y.flatten())
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            err = None
            if cfg.get("fitness") == "efb":
                with torch.no_grad():
                    err = F.softmax(out.flatten(0, 1).float(), -1); err[torch.arange(err.shape[0]), y.flatten()] -= 1
            for f in model.dendritic() + model.masked(): f.accumulate(cfg["beta"], err=err, loss=loss.detach())
            stopT = cfg.get("dst_stop", 0.75) * total
            if model.masked() and step % cfg.get("dT", 100) == 0 and 0 < step < stopT:
                frac = cfg.get("alpha", 0.3) * 0.5 * (1 + math.cos(math.pi * step / stopT))   # RigL cosine drop fraction
                rates = [f.rewire(frac) for f in model.masked()]
                log["swap"].append((step, sum(rates) / len(rates)))
            if cfg["rewire"] and step % cfg["R"] == 0 and step > 0 and step < cfg.get("rw_stop", 1.0) * total:
                rates = [f.rewire(cfg["nR"], cfg.get("consolidate", 0.0), cfg.get("margin", 0.0)) for f in model.dendritic()]
                if rates: log["swap"].append((step, sum(rates) / len(rates)))
            step += 1
            if step % cfg["eval_every"] == 0 or step == total:
                ev = {c: evaluate(model, corpora[c][1], cfg["ctx"], dev) for c in cfg.get("eval_on", [corpus])}
                rates = [b.ffn.spike_rate.item() for b in model.blocks if getattr(b.ffn, "spike_rate", None) is not None]
                br = {k_: sum(b.rates[k_].item() for b in model.blocks) / len(model.blocks)
                      for k_ in getattr(model.blocks[0], "rates", {})}
                if br: log.setdefault("layer_rates", []).append({"step": step, **br})
                log["curve"].append({"step": step, "phase": corpus, "train_bpc": loss.item() / math.log(2), **ev,
                                     **({"spike_rate": sum(rates) / len(rates)} if rates else {})})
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
