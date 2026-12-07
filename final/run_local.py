"""Run the whole live demo on your own laptop (Apple-silicon Mac GPU via MPS, NVIDIA GPU, or CPU).

    cd neural-combinatorial-rl-tsp
    python3 -m pip install torch numpy scipy elkai matplotlib
    python3 final/run_local.py

About 1-2 minutes on an M-series MacBook. Prints every result and saves them to
final/results/local/<device>/ (run.json + 3 figures). Send run.json back to add it to the slides.
"""
import os, sys, json, time, platform, subprocess
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); sys.path.insert(0, HERE)
import ncorl3 as N
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

def machine():
    name = platform.processor() or platform.machine()
    if sys.platform == 'darwin':
        try: name = subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True).stdout.strip() or name
        except Exception: pass
        try:
            mem = int(subprocess.run(['sysctl', '-n', 'hw.memsize'], capture_output=True, text=True).stdout) / 2**30; name += f', {mem:.0f} GB'
        except Exception: pass
    elif torch.cuda.is_available(): name = torch.cuda.get_device_name(0)
    return name

def sync(dev):
    if dev == 'cuda': torch.cuda.synchronize()
    elif dev == 'mps': torch.mps.synchronize()

def run(dev):
    R = {'device': dev, 'machine': machine(), 'torch': torch.__version__, 'python': platform.python_version()}
    out = f'{HERE}/results/local/{dev}'; os.makedirs(out, exist_ok=True)
    print(f'\n=== device: {dev} · {R["machine"]} · PyTorch {R["torch"]} ===')
    # 1) live training: 150 REINFORCE steps, Transformer + leave-one-out
    val = N.gen(500, 20, 1234).to(dev); t0 = time.time()
    _, curve, secs = N.train('attn', 'loo', seed=0, n=20, steps=150, tours=512, val=val, log_every=25, device=dev, verbose=True)
    R['train'] = {'steps': 150, 'tours': 76800, 'secs': round(secs, 1), 'val_start': round(curve[0][1], 4), 'val_end': round(curve[-1][1], 4), 'val_lkh': 3.8276}
    print(f'-> 76,800 training tours in {secs:.0f} s, validation {curve[0][1]:.2f} -> {curve[-1][1]:.3f} (LKH 3.83)')
    # 2) headline table on the midterm's 1,000 test maps, best seed checkpoint
    m = N.make_model('attn').to(dev); m.load_state_dict(torch.load('ckpt_v3/attn_loo_s0_best.pt', map_location=dev)); m.eval()
    x = N.gen(1000, 20, 2026).to(dev); LK = torch.tensor(json.load(open('results/classic_baselines.json'))['20']['lkh'], device=dev)
    gap = lambda L: ((L / LK - 1).mean() * 100).item(); ex = lambda L: (((L - LK).abs() < 1e-4).float().mean() * 100).item()
    def timed(f):
        sync(dev); t = time.time(); r = f(); sync(dev); return r, (time.time() - t) * 1000 / len(x)
    def sample_all(k, T, chunk=32000):
        o = []
        with torch.no_grad():
            for i in range(0, len(x), chunk // k):
                xb = x[i:i + chunk // k].repeat_interleave(k, 0); pi, _ = m(xb, 'sample', T); o.append(N.tour_len(xb, pi).view(-1, k).min(1).values)
        return torch.cat(o)
    rows = {}
    L, ms = timed(lambda: N.greedy_eval(m, x)); rows['greedy (1 tour)'] = (L, ms)
    torch.manual_seed(0); L, ms = timed(lambda: sample_all(160, 2.0)); rows['random sampling, best of 160'] = (L, ms)
    L, ms = timed(lambda: N.symmetric_greedy(m, x, 8, False)); rows['8 symmetric views'] = (L, ms)
    (L, T), ms = timed(lambda: N.symmetric_greedy(m, x, 8, True, max_tours=20000, return_tours=True)); rows['8 views x every start (160 tours)'] = (L, ms)
    xs = x.cpu().numpy().astype(np.float64); t0 = time.time()
    L2 = torch.tensor([N.tour_len(torch.tensor(p).unsqueeze(0), torch.tensor(N.two_opt(p, t)).unsqueeze(0)).item() for p, t in zip(xs, T.cpu().tolist())], device=dev)
    rows['160 symmetric + 2-opt'] = (L2, ms + (time.time() - t0) * 1000 / len(x))
    print(f'\n{"method (best seed, 1,000 maps)":36s}{"gap":>9s}{"exact":>9s}{"ms/map":>10s}')
    R['table'] = {}
    for k, (L, ms) in rows.items():
        R['table'][k] = {'gap': round(gap(L), 3), 'exact': round(ex(L), 1), 'ms_per_map': round(ms, 2)}
        print(f'{k:36s}{gap(L):8.2f}%{ex(L):8.1f}%{ms:10.2f}')
    # 3) figures: symmetry views and berlin52
    with torch.no_grad(): xa = N.dihedral8(x); pi8, _ = m(xa, 'greedy'); L8 = N.tour_len(xa, pi8).view(8, -1).T
    g8 = (L8 / LK[:, None] - 1) * 100; R['some_copy_better_pct'] = round(((g8.min(1).values < g8[:, 0] - 1e-6).float().mean() * 100).item(), 1)
    i = int(torch.where((g8.min(1).values < 0.01) & (g8[:, 0] > 3))[0][0])
    names = ['original', 'flip diagonal', 'mirror ↔', 'rotate 90°', 'mirror ↕', 'rotate −90°', 'rotate 180°', 'flip anti-diagonal']
    fig, axs = plt.subplots(2, 4, figsize=(16, 8.4))
    for k, ax in enumerate(axs.flat):
        p = xa[k * len(x) + i].cpu().numpy(); t = pi8[k * len(x) + i].cpu().numpy(); q = p[np.r_[t, t[0]]]; best = g8[i, k] < 0.01
        ax.plot(q[:, 0], q[:, 1], '-', color='#5B3DF5' if best else '#A1A1AA', lw=2.5); ax.scatter(p[:, 0], p[:, 1], s=34, c='white', edgecolors='#14172E', zorder=3)
        ax.set_title(f'{names[k]}: ' + ('OPTIMAL' if best else f'+{g8[i, k]:.1f}%'), color='#5B3DF5' if best else '#14172E', fontsize=14); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect('equal')
    plt.tight_layout(); plt.savefig(f'{out}/symmetry_views.png', dpi=150); plt.close()
    _, pts = N.read_tsplib('data/tsplib/berlin52.tsp'); P = np.array(pts); lo = P.min(0); sc = (P.max(0) - lo).max()
    xt = torch.tensor((P - lo) / sc, dtype=torch.float32, device=dev).unsqueeze(0); Dint = np.floor(np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1)) + 0.5)
    _, Tg = N.symmetric_greedy(m, xt, 1, False, return_tours=True); _, Ts = N.symmetric_greedy(m, xt, 8, True, return_tours=True); T2 = N.two_opt(P, Ts[0].tolist(), Dint)
    R['berlin52'] = {k: N.tsplib_len(P, t) for k, t in [('greedy', Tg[0].tolist()), ('symmetry', Ts[0].tolist()), ('symmetry+2opt', T2)]}; R['berlin52']['optimum'] = 7542
    print('\nberlin52 (52 real places in Berlin, optimum 7,542):', R['berlin52'])
    fig, axs = plt.subplots(1, 3, figsize=(18, 5.6))
    for ax, (lab, t, c) in zip(axs, [('greedy', Tg[0].tolist(), '#E8501F'), ('symmetry', Ts[0].tolist(), '#5B3DF5'), ('symmetry + 2-opt', T2, '#0089A8')]):
        q = P[np.r_[t, t[0]]]; Lb = N.tsplib_len(P, t); ax.plot(q[:, 0], q[:, 1], '-', color=c, lw=2.2); ax.scatter(P[:, 0], P[:, 1], s=20, c='white', edgecolors='#14172E', zorder=3)
        ax.set_title(f'{lab}: {Lb:,} ({(Lb / 7542 - 1) * 100:+.1f}%)', fontsize=14); ax.set_xticks([]); ax.set_yticks([]); ax.set_aspect('equal')
    plt.tight_layout(); plt.savefig(f'{out}/berlin52.png', dpi=150); plt.close()
    json.dump(R, open(f'{out}/run.json', 'w'), indent=1); print(f'\nsaved {out}/run.json and figures')
    return R

if __name__ == '__main__':
    need = ['ncorl2.py', 'results/classic_baselines.json', 'ckpt_v3/attn_loo_s0_best.pt', 'data/tsplib/berlin52.tsp']
    miss = [f for f in need if not os.path.exists(f)]
    if miss: sys.exit(f'Missing {miss} in {HERE}. Run this from inside the repo: python3 final/run_local.py')
    print('checks:'); subprocess.run([sys.executable, 'test_ncorl3.py'], check=False)
    dev = N.DEV
    try:
        run(dev)
    except (RuntimeError, NotImplementedError) as e:          # an op missing on the Mac GPU -> fall back to CPU
        print(f'\n{dev} failed ({type(e).__name__}: {e}); running on CPU instead'); run('cpu')
    if dev == 'mps' and '--cpu-too' in sys.argv: run('cpu')
