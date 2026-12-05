"""Evaluate the v3 CPU runs (re-trained LOO seeds, fair Transformer critic, POMO) + gradient-variance probe."""
import os as _os
BASE = _os.path.dirname(_os.path.abspath(__file__))
import json, os, sys, time, numpy as np, torch
sys.path.insert(0, BASE); import ncorl3 as N
from scipy import stats as st
torch.set_num_threads(2)
RES = _os.path.join(BASE, 'results')
C = json.load(open(f'{RES}/classic_baselines.json'))
x20, x50 = N.gen(1000, 20, 2026), N.gen(1000, 50, 2050)
lk20, lk50 = np.array(C['20']['lkh']), np.array(C['50']['lkh'])
def load(nm, best=True):
    m = N.make_model(nm.split('_')[0]); m.load_state_dict(torch.load(f'{BASE}/ckpt_v3/{nm}{"_best" if best else ""}.pt')); m.eval(); return m
out = json.load(open(f'{BASE}/results/v3/arms.json')) if os.path.exists(f'{BASE}/results/v3/arms.json') else {}
for bl in ['loo', 'critic', 'pomo']:
    for s in [0, 1, 2]:
        nm = f'attn_{bl}_s{s}'
        if nm in out or not os.path.exists(f'{BASE}/ckpt_v3/{nm}.pt'): continue
        m = load(nm); g = N.greedy_eval(m, x20).numpy()
        r = {'gap20': float((g / lk20 - 1).mean() * 100), 'per_graph': ((g / lk20 - 1) * 100).round(4).tolist(),
             'last20': float((N.greedy_eval(load(nm, False), x20).numpy() / lk20 - 1).mean() * 100),
             'gap50': float((N.greedy_eval(m, x50).numpy() / lk50 - 1).mean() * 100),
             'sym20': float((N.symmetric_greedy(m, x20, 8, True).numpy() / lk20 - 1).mean() * 100),
             'best_val': min(c[1] for c in json.load(open(f'{BASE}/results/v3/training_logs/{nm}.json'))['curve']),
             'secs': json.load(open(f'{BASE}/results/v3/training_logs/{nm}.json'))['secs']}
        out[nm] = r; print(nm, {k: round(v, 3) for k, v in r.items() if k != 'per_graph'}, flush=True)
        json.dump(out, open(f'{BASE}/results/v3/arms.json', 'w'))
# group summary + Welch tests (seed level)
def grp(bl, k='gap20'): return np.array([out[f'attn_{bl}_s{s}'][k] for s in [0, 1, 2] if f'attn_{bl}_s{s}' in out])
summ = {bl: {k: [float(grp(bl, k).mean()), float(grp(bl, k).std(ddof=1)) if len(grp(bl, k)) > 1 else 0.0] for k in ['gap20', 'last20', 'gap50', 'sym20']} for bl in ['loo', 'critic', 'pomo']}
orig = json.load(open(f'{RES}/cpu_study_summary.json'))['per_seed']
orig_v = {k: np.array([v['gap20'] for v in orig[k].values()]) for k in orig}
tests = {}
for a, b, va, vb in [('critic (Transformer)', 'critic (LSTM, original)', grp('critic'), orig_v['attn_critic']),
                     ('critic (Transformer)', 'moving average (original)', grp('critic'), orig_v['attn_ema']),
                     ('critic (Transformer)', 'leave-one-out (re-run)', grp('critic'), grp('loo')),
                     ('POMO', 'leave-one-out (re-run)', grp('pomo'), grp('loo')),
                     ('leave-one-out (re-run)', 'leave-one-out (original)', grp('loo'), orig_v['attn_loo'])]:
    if len(va) > 1 and len(vb) > 1: tests[f'{a} vs {b}'] = {'a': float(va.mean()), 'b': float(vb.mean()), 'p': float(st.ttest_ind(va, vb, equal_var=False).pvalue)}
print(json.dumps(summ, indent=0)); print(json.dumps(tests, indent=0))
json.dump({'summary': summ, 'tests': tests}, open(f'{BASE}/results/v3/arms_summary.json', 'w'), indent=1)

# gradient-variance probe on the fair-critic policy (last checkpoint, with its own trained critic)
if os.path.exists(f'{BASE}/ckpt_v3/attn_critic_s0_critic.pt') and '--probe' in sys.argv:
    pol = load('attn_critic_s0', best=False); cr = N.AttnCritic(); cr.load_state_dict(torch.load(f'{BASE}/ckpt_v3/attn_critic_s0_critic.pt')); cr.eval()
    xg = N.gen(32, 20, 4242); K = 8; torch.manual_seed(1)
    with torch.no_grad():
        oracle = torch.stack([N.tour_len(g.expand(1024, -1, -1), pol(g.expand(1024, -1, -1))[0]).mean() for g in xg]); crit = cr(xg)
    glob = oracle.mean().item(); rep = lambda v: v.repeat_interleave(K)
    BL = {'none': lambda x, L: torch.zeros_like(L), 'moving average': lambda x, L: torch.full_like(L, glob),
          'critic (trained)': lambda x, L: rep(crit), 'leave-one-out K=8': lambda x, L: ((L.view(-1, K).sum(1, keepdim=True) - L.view(-1, K)) / (K - 1)).view(-1),
          'oracle E[L|map]': lambda x, L: rep(oracle)}
    GV = {}
    for k, f in BL.items():
        t0 = time.time(); GV[k] = N.grad_variance(pol, xg, f, K=K, reps=40)[0]; print(k, GV[k], f'{time.time()-t0:.0f}s', flush=True)
    rel = {k: v / GV['none'] for k, v in GV.items()}
    r2 = float(1 - ((crit - oracle) ** 2).sum() / ((oracle - oracle.mean()) ** 2).sum())
    res = {'trace_cov': GV, 'relative': rel, 'critic_R2': r2, 'oracle_sd_across_maps': float(oracle.std()), 'critic_mae': float((crit - oracle).abs().mean())}
    print(res); json.dump(res, open(f'{BASE}/results/v3/grad_var.json', 'w'), indent=1)
