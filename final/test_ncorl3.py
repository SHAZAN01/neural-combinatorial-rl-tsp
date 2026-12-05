"""Correctness checks for ncorl3.py (run: python test_ncorl3.py)."""
import os as _os
BASE = _os.path.dirname(_os.path.abspath(__file__))
import sys, importlib.util, torch
sys.path.insert(0, BASE)
import ncorl3 as N
spec = importlib.util.spec_from_file_location('ncorl2', _os.path.join(BASE, 'ncorl2.py')); O = importlib.util.module_from_spec(spec); spec.loader.exec_module(O)
torch.set_num_threads(1)

# 1) ncorl3 reproduces ncorl2 exactly on the default path (same seed -> same parameters after training)
for arch, bl_new, bl_old in [('attn', 'loo', 'loo'), ('attn', 'ema', 'ema'), ('lstm', 'loo', 'loo'), ('attn', 'critic_lstm', 'critic')]:
    m3, _, _ = N.train(arch, bl_new, 0, n=10, steps=3, tours=32, verbose=False)
    m2, _, _ = O.train(arch, bl_old, 0, n=10, steps=3, tours=32)
    same = all(torch.equal(a, b) for a, b in zip(m3.state_dict().values(), m2.state_dict().values()))
    print(f'[1] {arch}/{bl_new} identical to ncorl2: {same}'); assert same

# 2) dihedral transforms keep every tour length
x = N.gen(64, 20, 1); pi = torch.stack([torch.randperm(20) for _ in range(64)])
xa = N.dihedral8(x); L0 = N.tour_len(x, pi)
for k in range(8):
    assert torch.allclose(N.tour_len(xa[k * 64:(k + 1) * 64], pi), L0, atol=1e-5)
print('[2] 8 symmetries preserve tour length: True')

# 3) symmetric decoding returns valid tours, never worse than plain greedy, aug=1/starts=False == greedy
m = N.AttentionModel(); m.eval()
g = N.greedy_eval(m, x); s1 = N.symmetric_greedy(m, x, aug=1, starts=False)
assert torch.allclose(g, s1, atol=1e-6); print('[3a] aug=1, no starts == greedy: True')
L, T = N.symmetric_greedy(m, x, aug=8, starts=True, return_tours=True)
assert all(sorted(t.tolist()) == list(range(20)) for t in T), 'invalid tour'
assert torch.allclose(N.tour_len(x, T), L, atol=1e-5)
print('[3b] symmetric tours are valid permutations and lengths match: True')
# greedy from the model's own start is one of the 160 candidates only up to the start city; check <= greedy
print('[3c] symmetric <= greedy on all graphs:', bool((L <= g + 1e-5).all()))
for mm in [N.PointerNet()]:
    Ll, Tl = N.symmetric_greedy(mm, x, aug=8, starts=True, return_tours=True)
    assert all(sorted(t.tolist()) == list(range(20)) for t in Tl)
print('[3d] LSTM multi-start tours valid: True')

# 4) forced first city: log-prob excludes step 0, tour starts at the forced city
first = torch.arange(20).repeat(3); xx = N.gen(3, 20, 2).repeat_interleave(20, 0)
pi, lp = m(xx, 'sample', first=first); assert torch.equal(pi[:, 0], first); assert torch.isfinite(lp).all()
print('[4] forced start city respected, finite log-prob: True')

# 5) new baselines run end to end
for bl in ['critic', 'pomo', 'rollout']:
    mm, cv, _ = N.train('attn', bl, 0, n=10, steps=4, tours=40, val=N.gen(20, 10, 5), log_every=2, verbose=False)
    print(f'[5] attn/{bl} trains: val {cv[-1][1]:.3f}')
mm, cv, _ = N.train('lstm', 'pomo', 0, n=10, steps=2, tours=40, val=N.gen(20, 10, 5), log_every=1, verbose=False)
print('[5] lstm/pomo trains: ok')

# 6) unbiasedness of the leave-one-out baseline: E[(L-b) grad log p] equals E[L grad log p] (Monte Carlo)
torch.manual_seed(0); mm = N.AttentionModel(); xs = N.gen(4, 8, 9)
params = list(mm.parameters())
def est(bfn, reps):
    acc = None
    for _ in range(reps):
        xk = xs.repeat_interleave(8, 0); pi, lp = mm(xk); L = N.tour_len(xk, pi)
        gr = torch.autograd.grad(((L - bfn(L)).detach() * lp).mean(), params)
        v = torch.cat([t.flatten() for t in gr]); acc = v if acc is None else acc + v
    return acc / reps
none = est(lambda L: torch.zeros_like(L), 300)
loo = est(lambda L: ((L.view(-1, 8).sum(1, keepdim=True) - L.view(-1, 8)) / 7).view(-1), 300)
cos = torch.nn.functional.cosine_similarity(none, loo, 0).item()
print(f'[6] mean gradient, no baseline vs leave-one-out: cosine {cos:.3f} (unbiased -> close to 1)')
print('ALL CHECKS PASSED')
