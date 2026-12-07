"""ncorl3.py - Neural Combinatorial Optimization (Bello et al., 2017), final-project code, v3.

What is new compared with ncorl2.py (all ncorl2 results are reproduced bit-for-bit by the
same flags, because the default code path and the order of random draws are unchanged):

  Models     PointerNet (LSTM, paper) and AttentionModel (Transformer, Kool et al. 2019).
             Both accept `first=` to force the first city (needed for multi-start / POMO).
  Baselines  ema          exponential moving average (pemami4911 repo)
             critic       critic with the SAME encoder type as the actor (fair comparison)
             critic_lstm  the paper's LSTM critic for every actor (ncorl2 behaviour)
             loo          leave-one-out over K samples of the same graph (Kool et al. 2019b)
             rollout      greedy rollout of a frozen policy, replaced by a paired t-test (Kool et al. 2019)
             pomo         n rollouts per graph, one from each start city, shared mean (Kwon et al. 2020)
  Decoding   greedy, sampling, and symmetry decoding: greedy from every start city x the 8
             symmetries of the unit square (rotations/reflections), keep the shortest.
             Tour length is invariant to these transforms, the network is not, so they are free search.
  Analysis   gradient-variance probe for any baseline, 2-opt polishing, TSPLIB loader.
"""
import math, time, json, argparse, copy
import torch, torch.nn as nn, torch.nn.functional as F

DEV = ('cuda' if torch.cuda.is_available() else
       'mps' if getattr(torch.backends, 'mps', None) is not None and torch.backends.mps.is_available() else 'cpu')   # NVIDIA GPU, Apple-silicon GPU, or CPU

# ---------------------------------------------------------------- data and tour length
def gen(nb, n, seed):
    """nb uniform TSP graphs with n cities in [0,1]^2 (same generator as the midterm)."""
    g = torch.Generator().manual_seed(seed)
    return torch.rand(nb, n, 2, generator=g)

def gen_clustered(nb, n, seed, k=3, sd=0.07):
    """Distribution-shift test: cities drawn around k random centres (delivery-like clusters)."""
    g = torch.Generator().manual_seed(seed)
    c = 0.15 + 0.7 * torch.rand(nb, k, 2, generator=g)
    which = torch.randint(0, k, (nb, n), generator=g)
    x = c.gather(1, which.unsqueeze(-1).expand(-1, -1, 2)) + sd * torch.randn(nb, n, 2, generator=g)
    return x.clamp(0, 1)

def tour_len(x, pi):
    """Eq. (1) of the paper: closed-tour Euclidean length. x: B x n x 2, pi: B x n."""
    d = x.gather(1, pi.unsqueeze(-1).expand(-1, -1, 2))
    return (d - d.roll(-1, dims=1)).norm(dim=-1).sum(1)

def dihedral8(x):
    """The 8 symmetries of the unit square. Returns 8B x n x 2 (block k = transform k)."""
    a, b = x[..., :1], x[..., 1:]
    return torch.cat([torch.cat(p, -1) for p in [(a, b), (b, a), (1 - a, b), (b, 1 - a),
                                                  (a, 1 - b), (1 - b, a), (1 - a, 1 - b), (1 - b, 1 - a)]], 0)

# ---------------------------------------------------------------- LSTM pointer network (paper, Sec. 3)
class Ptr(nn.Module):
    """Pointing / glimpse attention, paper Appendix A.1, Eq. (8): u_i = v^T tanh(W_ref r_i + W_q q)."""
    def __init__(s, d, C=None):
        super().__init__()
        s.Wq, s.Wr = nn.Linear(d, d, bias=False), nn.Linear(d, d)
        s.v = nn.Parameter(torch.empty(d).uniform_(-1 / math.sqrt(d), 1 / math.sqrt(d)))
        s.C = C
    def logits(s, q, rp, mask):
        u = (s.v * torch.tanh(rp + s.Wq(q).unsqueeze(1))).sum(-1)
        if s.C: u = s.C * torch.tanh(u)                 # logit clipping, Eq. (16), C = 10
        return u.masked_fill(mask, float('-inf'))       # visited cities -> probability 0

class PointerNet(nn.Module):
    def __init__(s, d=128, C=10.0, glimpses=1):
        super().__init__()
        s.emb = nn.Linear(2, d, bias=False)
        s.enc = nn.LSTM(d, d, batch_first=True)
        s.dec = nn.LSTMCell(d, d)
        s.start = nn.Parameter(torch.empty(d).uniform_(-1 / math.sqrt(d), 1 / math.sqrt(d)))
        s.g = Ptr(d); s.p = Ptr(d, C); s.ng = glimpses
        for p in s.parameters(): nn.init.uniform_(p, -0.08, 0.08)   # paper Sec. 5.1
    def forward(s, x, mode='sample', T=1.0, first=None):
        B, n, _ = x.shape
        e = s.emb(x); ref, (h, c) = s.enc(e); h, c = h[0], c[0]
        rg, rp = s.g.Wr(ref), s.p.Wr(ref)
        mask = torch.zeros(B, n, dtype=torch.bool, device=x.device)
        inp = s.start.expand(B, -1); ar = torch.arange(B, device=x.device)
        pis, lps = [], []
        for t in range(n):
            h, c = s.dec(inp, (h, c)); q = h
            for _ in range(s.ng):                                       # one glimpse
                a = F.softmax(s.g.logits(q, rg, mask), -1)
                q = (a.unsqueeze(-1) * rg).sum(1)
            if t == 0 and first is not None:
                nxt = first                                             # forced start city
            else:
                lp = F.log_softmax(s.p.logits(q, rp, mask) / T, -1)     # Eq. (15) temperature
                nxt = lp.argmax(-1) if mode == 'greedy' else torch.multinomial(lp.exp(), 1).squeeze(1)
                lps.append(lp[ar, nxt])
            pis.append(nxt)
            mask = mask.clone(); mask[ar, nxt] = True
            inp = e[ar, nxt]
        return torch.stack(pis, 1), torch.stack(lps, 1).sum(1)          # Eq. (2): log p = sum of steps

class Critic(nn.Module):
    """Paper's critic (Sec. 4): LSTM encoder + P=3 process steps + 2-layer ReLU decoder."""
    def __init__(s, d=128, P=3):
        super().__init__()
        s.emb = nn.Linear(2, d, bias=False); s.enc = nn.LSTM(d, d, batch_first=True)
        s.g = Ptr(d); s.P = P
        s.out = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
    def forward(s, x):
        ref, (h, _) = s.enc(s.emb(x)); q = h[0]; rg = s.g.Wr(ref)
        mask = torch.zeros(x.shape[:2], dtype=torch.bool, device=x.device)
        for _ in range(s.P):
            a = F.softmax(s.g.logits(q, rg, mask), -1); q = (a.unsqueeze(-1) * rg).sum(1)
        return s.out(q).squeeze(-1)

# ---------------------------------------------------------------- Transformer attention model (Kool et al. 2019)
class EncLayer(nn.Module):
    def __init__(s, d, h=8, ff=512):
        super().__init__()
        s.mha = nn.MultiheadAttention(d, h, batch_first=True)
        s.bn1, s.bn2 = nn.BatchNorm1d(d), nn.BatchNorm1d(d)
        s.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Linear(ff, d))
    def bn(s, m, x): return m(x.transpose(1, 2)).transpose(1, 2)
    def forward(s, x):
        x = s.bn(s.bn1, x + s.mha(x, x, x, need_weights=False)[0])
        return s.bn(s.bn2, x + s.ff(x))

class AttentionModel(nn.Module):
    """No positional encoding: the encoder treats the cities as a SET (permutation-equivariant)."""
    def __init__(s, d=128, L=3, h=8, C=10.0):
        super().__init__()
        s.d, s.h, s.C = d, h, C
        s.init = nn.Linear(2, d); s.layers = nn.ModuleList([EncLayer(d, h) for _ in range(L)])
        s.Wkvl = nn.Linear(d, 3 * d, bias=False); s.Wctx = nn.Linear(3 * d, d, bias=False)
        s.Wo = nn.Linear(d, d, bias=False)
        s.ph = nn.Parameter(torch.empty(2 * d).uniform_(-1, 1))
    def encode(s, x):
        e = s.init(x)
        for l in s.layers: e = l(e)
        return e
    def forward(s, x, mode='sample', T=1.0, first=None, e=None):
        B, n, _ = x.shape; d, H = s.d, s.h; dk = d // H
        if e is None: e = s.encode(x)
        gm = e.mean(1)                                                  # graph embedding
        K, V, KL = s.Wkvl(e).chunk(3, -1)
        Kh = K.view(B, n, H, dk).transpose(1, 2); Vh = V.view(B, n, H, dk).transpose(1, 2)
        mask = torch.zeros(B, n, dtype=torch.bool, device=x.device); ar = torch.arange(B, device=x.device)
        f = l = None; pis, lps = [], []
        for t in range(n):
            if t == 0 and first is not None:
                nxt = first
            else:
                fl = s.ph.expand(B, -1) if t == 0 else torch.cat([e[ar, f], e[ar, l]], -1)
                q = s.Wctx(torch.cat([gm, fl], -1))                     # context: graph, first, last city
                qh = q.view(B, H, 1, dk)
                comp = (qh @ Kh.transpose(-1, -2)) / math.sqrt(dk)
                comp = comp.masked_fill(mask[:, None, None, :], float('-inf'))
                glim = s.Wo((F.softmax(comp, -1) @ Vh).view(B, d))     # multi-head glimpse
                u = (glim.unsqueeze(1) * KL).sum(-1) / math.sqrt(d)
                u = (s.C * torch.tanh(u)).masked_fill(mask, float('-inf'))
                lp = F.log_softmax(u / T, -1)
                nxt = lp.argmax(-1) if mode == 'greedy' else torch.multinomial(lp.exp(), 1).squeeze(1)
                lps.append(lp[ar, nxt])
            pis.append(nxt)
            if t == 0: f = nxt
            l = nxt
            mask = mask.clone(); mask[ar, nxt] = True
        return torch.stack(pis, 1), torch.stack(lps, 1).sum(1)

class AttnCritic(nn.Module):
    """Critic with the same Transformer encoder as the actor: mean-pooled embedding -> 2-layer MLP."""
    def __init__(s, d=128, L=3, h=8):
        super().__init__()
        s.init = nn.Linear(2, d); s.layers = nn.ModuleList([EncLayer(d, h) for _ in range(L)])
        s.out = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, 1))
    def forward(s, x):
        e = s.init(x)
        for l in s.layers: e = l(e)
        return s.out(e.mean(1)).squeeze(-1)

def make_model(arch):
    return PointerNet() if arch == 'lstm' else AttentionModel()

def make_critic(arch, baseline):
    return Critic() if (baseline == 'critic_lstm' or arch == 'lstm') else AttnCritic()

# ---------------------------------------------------------------- decoding / evaluation
@torch.no_grad()
def greedy_eval(model, x, bs=500):
    was = model.training; model.eval(); out = []
    for i in range(0, len(x), bs):
        pi, _ = model(x[i:i + bs], 'greedy'); out.append(tour_len(x[i:i + bs], pi))
    model.train(was); return torch.cat(out)

@torch.no_grad()
def sample_best(model, x, n_samples=1280, T=1.0, chunk=1280):
    """Best of n_samples sampled tours per graph. Returns (best length per graph, all lengths)."""
    was = model.training; model.eval(); best, allL = [], []
    for g in x:
        Ls = []; left = n_samples
        while left > 0:
            m = min(chunk, left); xx = g.unsqueeze(0).expand(m, -1, -1)
            pi, _ = model(xx, 'sample', T); Ls.append(tour_len(xx, pi)); left -= m
        Ls = torch.cat(Ls); allL.append(Ls); best.append(Ls.min())
    model.train(was); return torch.stack(best), torch.stack(allL)

@torch.no_grad()
def symmetric_greedy(model, x, aug=8, starts=True, max_tours=20000, return_tours=False):
    """Greedy decoding from every start city x `aug` square symmetries; keep the shortest tour.
    aug in {1, 8}; starts=False keeps the model's own first city. Deterministic: no temperature."""
    was = model.training; model.eval()
    B, n, _ = x.shape; S = n if starts else 1; A = aug
    per_graph = A * S; gb = max(1, max_tours // per_graph)
    bestL, bestT = [], []
    for i in range(0, B, gb):
        xb = x[i:i + gb]; b = len(xb)
        xa = dihedral8(xb) if A == 8 else xb                           # (A*b) x n x 2
        xa = xa.view(A, b, n, 2).transpose(0, 1).reshape(b * A, n, 2)  # graph-major
        if S > 1:
            if isinstance(model, AttentionModel):
                e = model.encode(xa).repeat_interleave(S, 0)            # encode once, decode n times
            xs = xa.repeat_interleave(S, 0); first = torch.arange(n, device=x.device).repeat(b * A)
            pi, _ = model(xs, 'greedy', first=first, e=e) if isinstance(model, AttentionModel) \
                else model(xs, 'greedy', first=first)
        else:
            pi, _ = model(xa, 'greedy')
        xo = xb.repeat_interleave(A * S, 0)                             # lengths on the ORIGINAL coordinates
        L = tour_len(xo, pi).view(b, A * S); j = L.argmin(1)
        bestL.append(L.min(1).values)
        if return_tours: bestT.append(pi.view(b, A * S, n)[torch.arange(b), j])
    model.train(was)
    return (torch.cat(bestL), torch.cat(bestT)) if return_tours else torch.cat(bestL)

# ---------------------------------------------------------------- classic heuristics (numpy)
def two_opt(pts, t, D=None):
    """First-improvement 2-opt with a vectorised inner loop; returns an improved tour (list)."""
    import numpy as np
    t = np.array(t); n = len(t)
    if D is None: D = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))
    improved = True
    while improved:
        improved = False
        for i in range(n - 1):
            a, b = t[i], t[i + 1]; j = np.arange(i + 2, n if i > 0 else n - 1)
            if len(j) == 0: continue
            c, d = t[j], t[(j + 1) % n]; delta = D[a, c] + D[b, d] - D[a, b] - D[c, d]; k = np.argmin(delta)
            if delta[k] < -1e-10: jj = j[k]; t[i + 1:jj + 1] = t[i + 1:jj + 1][::-1]; improved = True
    return t.tolist()

def read_tsplib(path):
    """EUC_2D TSPLIB instance -> (name, float coords Nx2)."""
    name, pts, on = None, [], False
    for line in open(path):
        line = line.strip()
        if line.startswith('NAME'): name = line.split(':')[-1].strip()
        elif line.startswith('NODE_COORD_SECTION'): on = True
        elif line.startswith('EOF'): break
        elif on and line:
            _, a, b = line.split()[:3]; pts.append((float(a), float(b)))
    return name, pts

def tsplib_len(P, t):
    """TSPLIB EUC_2D length: each edge rounded to the nearest integer (nint)."""
    import numpy as np
    q = P[t]; return int(np.floor(np.linalg.norm(q - np.roll(q, -1, 0), axis=1) + 0.5).sum())

# ---------------------------------------------------------------- training (Algorithm 1 + modern baselines)
def _paired_better(model, bl_model, xe):
    """Kool et al.: replace the rollout baseline if the policy is better (one-sided paired t-test, p < 0.05)."""
    a, b = greedy_eval(model, xe), greedy_eval(bl_model, xe); d = a - b
    t = d.mean() / (d.std() / math.sqrt(len(d)) + 1e-12)
    p = 0.5 * math.erfc(-t.item() / math.sqrt(2))                     # normal approx., n >= 1000
    return (d.mean() < 0).item() and p < 0.05, a.mean().item(), b.mean().item()

def train(arch, baseline, seed, n=20, steps=2500, tours=256, K=8, lr=1e-3, val=None, log_every=100,
          out=None, device='cpu', lr_decay=0.96, verbose=True):
    torch.manual_seed(seed)
    model = make_model(arch).to(device); opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, 5000, lr_decay)
    critic = copt = None
    if baseline in ('critic', 'critic_lstm'):
        critic = make_critic(arch, baseline).to(device); copt = torch.optim.Adam(critic.parameters(), lr=lr)
    ema = None; beta = 0.8; gen_ = torch.Generator().manual_seed(10_000 + seed)
    bl_model = None; epoch = max(100, steps // 20); n_updates = 0
    if baseline == 'rollout':
        bl_model = copy.deepcopy(model).eval(); xe_seed = 50_000 + seed
    curve = []; t0 = time.time(); best_v = float('inf')
    for step in range(1, steps + 1):
        first = None
        if baseline == 'loo':
            xg = torch.rand(tours // K, n, 2, generator=gen_); x = xg.repeat_interleave(K, 0)
        elif baseline == 'pomo':
            G = max(1, tours // n); xg = torch.rand(G, n, 2, generator=gen_); x = xg.repeat_interleave(n, 0)
            first = torch.arange(n).repeat(G).to(device)
        else:
            x = torch.rand(tours, n, 2, generator=gen_)
        x = x.to(device)
        pi, lp = model(x, first=first) if first is not None else model(x)
        L = tour_len(x, pi)
        if baseline == 'ema' or (baseline == 'rollout' and step <= epoch):   # rollout: EMA warm-up epoch
            ema = L.mean().item() if ema is None else beta * ema + (1 - beta) * L.mean().item()
            b = torch.full_like(L, ema)
        elif baseline in ('critic', 'critic_lstm'):
            bc = critic(x); b = bc.detach()
            closs = F.mse_loss(bc, L.detach()); copt.zero_grad(); closs.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 1.0); copt.step()
        elif baseline == 'loo':
            Lk = L.view(-1, K); b = ((Lk.sum(1, keepdim=True) - Lk) / (K - 1)).view(-1)
        elif baseline == 'pomo':
            b = L.view(-1, n).mean(1, keepdim=True).expand(-1, n).reshape(-1)
        elif baseline == 'rollout':
            with torch.no_grad(): b = tour_len(x, bl_model(x, 'greedy')[0])
        loss = ((L - b).detach() * lp).mean()                           # REINFORCE, Eq. (4)-(5)
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if baseline == 'rollout' and step % epoch == 0:
            xe = gen(1000, n, xe_seed + step).to(device)
            ok, m_now, m_bl = _paired_better(model, bl_model, xe)
            if ok: bl_model = copy.deepcopy(model).eval(); n_updates += 1
        if val is not None and (step % log_every == 0 or step == 1):
            v = greedy_eval(model, val).mean().item(); curve.append((step, v, time.time() - t0))
            if out and v < best_v:
                best_v = v; torch.save(model.state_dict(), out.replace('.pt', '_best.pt'))
            if verbose: print(f'{arch}/{baseline}/s{seed} step {step} val {v:.4f} t {time.time()-t0:.0f}s', flush=True)
    if out:
        torch.save(model.state_dict(), out)
        if critic is not None: torch.save(critic.state_dict(), out.replace('.pt', '_critic.pt'))
    return model, curve, time.time() - t0

# ---------------------------------------------------------------- gradient-variance probe (why baselines matter)
def grad_variance(model, x_graphs, baseline_fn, K=8, reps=30, gen_seed=0):
    """Trace of the covariance of the REINFORCE gradient estimate, over `reps` independent
    estimates on the same graphs. baseline_fn(x, L) -> b. Lower = less noisy learning signal.
    The model is used as given (call .eval() first for a fixed policy with BatchNorm running stats)."""
    torch.manual_seed(gen_seed); params = [p for p in model.parameters() if p.requires_grad]
    G = []
    x = x_graphs.repeat_interleave(K, 0)
    for _ in range(reps):
        pi, lp = model(x); L = tour_len(x, pi); b = baseline_fn(x, L)
        g = torch.autograd.grad(((L - b).detach() * lp).mean(), params)
        G.append(torch.cat([t.flatten() for t in g]))
    G = torch.stack(G); return G.var(0).sum().item(), G.mean(0).norm().item()

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch', default='attn'); ap.add_argument('--baseline', default='loo')
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--steps', type=int, default=2500)
    ap.add_argument('--tours', type=int, default=256); ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--n', type=int, default=20); ap.add_argument('--tag', default='')
    ap.add_argument('--log_every', type=int, default=25); ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--device', default=DEV); ap.add_argument('--outdir', default='.')
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    if a.device == 'cuda': torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    import os; os.makedirs(f'{a.outdir}/ckpt', exist_ok=True); os.makedirs(f'{a.outdir}/logs', exist_ok=True)
    val = gen(500, a.n, 1234).to(a.device)
    name = f'{a.arch}_{a.baseline}_s{a.seed}{a.tag}'
    model, curve, secs = train(a.arch, a.baseline, a.seed, a.n, a.steps, a.tours, lr=a.lr, val=val,
                               log_every=a.log_every, out=f'{a.outdir}/ckpt/{name}.pt', device=a.device)
    json.dump({'name': name, 'curve': curve, 'secs': secs, 'args': vars(a)}, open(f'{a.outdir}/logs/{name}.json', 'w'))
