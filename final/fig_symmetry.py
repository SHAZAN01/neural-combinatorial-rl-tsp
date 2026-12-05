"""Figure for the RQ5 slide: one test map, its 8 square symmetries, the greedy tour on each copy."""
import os as _os
BASE = _os.path.dirname(_os.path.abspath(__file__))
import sys, json, numpy as np, torch
sys.path.insert(0, BASE); import ncorl3 as N
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
torch.set_num_threads(1)
PUR, ORA, GRY, INK, MUT = '#5B3DF5', '#E8501F', '#C9CCDA', '#14172E', '#5B6178'
lk = np.array(json.load(open(f'{BASE}/results/classic_baselines.json'))['20']['lkh'])
m = N.AttentionModel(); m.load_state_dict(torch.load(f'{BASE}/ckpt_v3/attn_loo_s0_best.pt')); m.eval()
x = N.gen(1000, 20, 2026)
xa = N.dihedral8(x)                                    # 8000 x 20 x 2, block k = transform k
with torch.no_grad(): pi, _ = m(xa, 'greedy')
L = N.tour_len(xa, pi).view(8, 1000).T                 # 1000 x 8
gaps = (L.numpy() / lk[:, None] - 1) * 100
spread = gaps.max(1) - gaps.min(1)
# a representative map: identity-greedy gap near the median of maps where the copies disagree
cand = np.where((gaps.min(1) < 0.01) & (gaps[:, 0] > 3))[0]
g = int(cand[np.argsort(np.abs(gaps[cand, 0] - np.median(gaps[cand, 0])))[0]])
print('graph', g, 'gaps', gaps[g].round(2), 'share of maps where some copy beats identity:', ((gaps.min(1) < gaps[:, 0] - 1e-6).mean() * 100).round(1))
labels = ['original', 'flip diagonal', 'mirror ↔', 'rotate 90°', 'mirror ↕', 'rotate −90°', 'rotate 180°', 'flip anti-diag.']
fig, axs = plt.subplots(2, 4, figsize=(12, 6.4))
bestset = set(np.where(gaps[g] <= 0.005)[0].tolist())
for k, ax in enumerate(axs.flat):
    p = xa[k * 1000 + g].numpy(); t = pi[k * 1000 + g].numpy(); q = p[np.r_[t, t[0]]]
    c = PUR if k in bestset else (INK if k == 0 else '#8D93A8')
    ax.plot(q[:, 0], q[:, 1], '-', color=c, lw=2.4 if (k == 0 or k in bestset) else 1.6, zorder=1)
    ax.scatter(p[:, 0], p[:, 1], s=22, facecolor='white', edgecolor=INK, lw=1.2, zorder=2)
    ax.set_xlim(-0.04, 1.04); ax.set_ylim(-0.04, 1.04); ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color(PUR if k in bestset else '#E3E5EE'); s.set_linewidth(2.5 if k in bestset else 1)
    ax.set_title(f'{labels[k]}\n+{gaps[g, k]:.1f}% vs LKH' if gaps[g, k] > 0.005 else f'{labels[k]}\noptimal (= LKH)',
                 fontsize=13, color=PUR if k in bestset else (INK if k == 0 else MUT), fontweight='bold' if (k == 0 or k in bestset) else 'normal')
fig.tight_layout(h_pad=2.2, w_pad=0.6)
fig.savefig(f'{BASE}/figs/symmetry_demo.png', dpi=220, facecolor='white')
json.dump({'graph': g, 'gaps': gaps[g].tolist(), 'pct_maps_some_copy_better': float((gaps.min(1) < gaps[:, 0] - 1e-6).mean() * 100),
           'mean_spread_pts': float(spread.mean())}, open(f'{BASE}/results/v3/symmetry_demo.json', 'w'))
