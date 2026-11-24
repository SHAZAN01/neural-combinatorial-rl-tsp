"""Neural Combinatorial Optimization (Bello et al., 2017) - final-project rebuild.
Models : LSTM pointer network (paper) and Transformer attention model (Kool et al., 2019).
Baselines for REINFORCE: exponential moving average (EMA), critic network (paper),
leave-one-out multi-sample baseline (Kool et al., 2019b, 'Buy 4 REINFORCE samples').
"""
import math, time, json, argparse
import torch, torch.nn as nn, torch.nn.functional as F

# ---------------------------------------------------------------- utils
def gen(nb, n, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.rand(nb, n, 2, generator=g)

def tour_len(x, pi):
    d = x.gather(1, pi.unsqueeze(-1).expand(-1, -1, 2))
    return (d - d.roll(-1, dims=1)).norm(dim=-1).sum(1)

# ---------------------------------------------------------------- LSTM pointer network
class Ptr(nn.Module):
    def __init__(s, d, C=None):
        super().__init__()
        s.Wq, s.Wr = nn.Linear(d, d, bias=False), nn.Linear(d, d)
        s.v = nn.Parameter(torch.empty(d).uniform_(-1 / math.sqrt(d), 1 / math.sqrt(d)))
        s.C = C
    def logits(s, q, rp, mask):
        u = (s.v * torch.tanh(rp + s.Wq(q).unsqueeze(1))).sum(-1)
        if s.C: u = s.C * torch.tanh(u)
        return u.masked_fill(mask, float('-inf'))

class PointerNet(nn.Module):
    def __init__(s, d=128, C=10.0, glimpses=1):
        super().__init__()
        s.emb = nn.Linear(2, d, bias=False)
        s.enc = nn.LSTM(d, d, batch_first=True)
        s.dec = nn.LSTMCell(d, d)
        s.start = nn.Parameter(torch.empty(d).uniform_(-1 / math.sqrt(d), 1 / math.sqrt(d)))
        s.g = Ptr(d); s.p = Ptr(d, C); s.ng = glimpses
        for p in s.parameters(): nn.init.uniform_(p, -0.08, 0.08)
    def forward(s, x, mode='sample', T=1.0):
        B, n, _ = x.shape
        e = s.emb(x); ref, (h, c) = s.enc(e); h, c = h[0], c[0]
        rg, rp = s.g.Wr(ref), s.p.Wr(ref)
        mask = torch.zeros(B, n, dtype=torch.bool, device=x.device)
        inp = s.start.expand(B, -1); ar = torch.arange(B, device=x.device)
        pis, lps = [], []
        for t in range(n):
            h, c = s.dec(inp, (h, c)); q = h
            for _ in range(s.ng):
                a = F.softmax(s.g.logits(q, rg, mask), -1)
                q = (a.unsqueeze(-1) * rg).sum(1)
            lp = F.log_softmax(s.p.logits(q, rp, mask) / T, -1)
            nxt = lp.argmax(-1) if mode == 'greedy' else torch.multinomial(lp.exp(), 1).squeeze(1)
            pis.append(nxt); lps.append(lp[ar, nxt])
            mask = mask.clone(); mask[ar, nxt] = True
            inp = e[ar, nxt]
        return torch.stack(pis, 1), torch.stack(lps, 1).sum(1)

class Critic(nn.Module):  # LSTM encoder + 3 process steps + 2-layer ReLU decoder (paper Sec. 4)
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
    def __init__(s, d=128, L=3, h=8, C=10.0):
        super().__init__()
        s.d, s.h, s.C = d, h, C
        s.init = nn.Linear(2, d); s.layers = nn.ModuleList([EncLayer(d, h) for _ in range(L)])
        s.Wkvl = nn.Linear(d, 3 * d, bias=False); s.Wctx = nn.Linear(3 * d, d, bias=False)
        s.Wo = nn.Linear(d, d, bias=False)
        s.ph = nn.Parameter(torch.empty(2 * d).uniform_(-1, 1))
    def forward(s, x, mode='sample', T=1.0):
        B, n, _ = x.shape; d, H = s.d, s.h; dk = d // H
        e = s.init(x)
        for l in s.layers: e = l(e)
        gm = e.mean(1)
        K, V, KL = s.Wkvl(e).chunk(3, -1)
        Kh = K.view(B, n, H, dk).transpose(1, 2); Vh = V.view(B, n, H, dk).transpose(1, 2)
        mask = torch.zeros(B, n, dtype=torch.bool, device=x.device); ar = torch.arange(B, device=x.device)
        first = last = None; pis, lps = [], []
        for t in range(n):
            fl = s.ph.expand(B, -1) if t == 0 else torch.cat([e[ar, first], e[ar, last]], -1)
            q = s.Wctx(torch.cat([gm, fl], -1))
            qh = q.view(B, H, 1, dk)
            comp = (qh @ Kh.transpose(-1, -2)) / math.sqrt(dk)
            comp = comp.masked_fill(mask[:, None, None, :], float('-inf'))
            glim = (F.softmax(comp, -1) @ Vh).view(B, d)
            glim = s.Wo(glim)
            u = (glim.unsqueeze(1) * KL).sum(-1) / math.sqrt(d)
            u = (s.C * torch.tanh(u)).masked_fill(mask, float('-inf'))
            lp = F.log_softmax(u / T, -1)
            nxt = lp.argmax(-1) if mode == 'greedy' else torch.multinomial(lp.exp(), 1).squeeze(1)
            pis.append(nxt); lps.append(lp[ar, nxt])
            if t == 0: first = nxt
            last = nxt
            mask = mask.clone(); mask[ar, nxt] = True
        return torch.stack(pis, 1), torch.stack(lps, 1).sum(1)

def make_model(arch):
    return PointerNet() if arch == 'lstm' else AttentionModel()

# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def greedy_eval(model, x, bs=500):
    was = model.training; model.eval(); out = []
    for i in range(0, len(x), bs):
        pi, _ = model(x[i:i + bs], 'greedy'); out.append(tour_len(x[i:i + bs], pi))
    model.train(was); return torch.cat(out)

@torch.no_grad()
def sample_eval(model, x, n_samples=1280, T=1.0, chunk=1280):
    """best-of-n_samples per graph; returns best length per graph and best-so-far curve at checkpoints."""
    model.eval(); best = []
    for g in x:
        b = float('inf'); left = n_samples
        while left > 0:
            m = min(chunk, left); xx = g.unsqueeze(0).expand(m, -1, -1)
            pi, _ = model(xx, 'sample', T); b = min(b, tour_len(xx, pi).min().item()); left -= m
        best.append(b)
    model.train(); return torch.tensor(best)

# ---------------------------------------------------------------- training
def train(arch, baseline, seed, n=20, steps=2500, tours=256, K=8, lr=1e-3, val=None, log_every=100, out=None):
    torch.manual_seed(seed)
    model = make_model(arch); opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, 5000, 0.96)
    critic = copt = None
    if baseline == 'critic':
        critic = Critic(); copt = torch.optim.Adam(critic.parameters(), lr=lr)
    ema = None; beta = 0.8; gen_ = torch.Generator().manual_seed(10_000 + seed)
    curve = []; t0 = time.time(); best_v = float('inf')
    for step in range(1, steps + 1):
        if baseline == 'loo':
            xg = torch.rand(tours // K, n, 2, generator=gen_); x = xg.repeat_interleave(K, 0)
        else:
            x = torch.rand(tours, n, 2, generator=gen_)
        pi, lp = model(x); L = tour_len(x, pi)
        if baseline == 'ema':
            ema = L.mean().item() if ema is None else beta * ema + (1 - beta) * L.mean().item()
            b = torch.full_like(L, ema)
        elif baseline == 'critic':
            bc = critic(x); b = bc.detach()
            closs = F.mse_loss(bc, L.detach()); copt.zero_grad(); closs.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 1.0); copt.step()
        elif baseline == 'loo':
            Lk = L.view(-1, K); b = ((Lk.sum(1, keepdim=True) - Lk) / (K - 1)).view(-1)
        loss = ((L - b).detach() * lp).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if val is not None and (step % log_every == 0 or step == 1):
            v = greedy_eval(model, val).mean().item(); curve.append((step, v, time.time() - t0))
            if out and v < best_v: best_v = v; torch.save(model.state_dict(), out.replace('.pt', '_best.pt'))
            print(f'{arch}/{baseline}/s{seed} step {step} val {v:.4f} t {time.time()-t0:.0f}s', flush=True)
    if out: torch.save(model.state_dict(), out)
    return model, curve, time.time() - t0

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch', default='lstm'); ap.add_argument('--baseline', default='critic')
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--steps', type=int, default=2500)
    ap.add_argument('--tours', type=int, default=256); ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--n', type=int, default=20); ap.add_argument('--tag', default=''); ap.add_argument('--log_every', type=int, default=25)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    val = gen(500, a.n, 1234)
    name = f'{a.arch}_{a.baseline}_s{a.seed}{a.tag}'
    model, curve, secs = train(a.arch, a.baseline, a.seed, a.n, a.steps, a.tours, val=val, log_every=a.log_every, out=f'ckpt/{name}.pt')
    json.dump({'name': name, 'curve': curve, 'secs': secs, 'args': vars(a)}, open(f'logs/{name}.json', 'w'))
