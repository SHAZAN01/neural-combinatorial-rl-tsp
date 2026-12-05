"""Final-project v3 study (CPU): symmetry decoding, 2-opt hybrid, generalization, clustered maps, TSPLIB.
Usage: python study_v3.py --part A --seeds 0 1 2
Writes results_v3/<part>.json. All reference lengths: LKH (elkai) or TSPLIB proven optima."""
import os as _os
BASE = _os.path.dirname(_os.path.abspath(__file__))
import argparse, json, time, os, glob, sys
import numpy as np, torch
sys.path.insert(0, BASE)
import ncorl3 as N

RES = _os.path.join(BASE, 'results')
OUT = _os.path.join(BASE, 'results', 'v3'); os.makedirs(OUT, exist_ok=True)
SETS = {10: 2010, 20: 2026, 30: 2030, 50: 2050}
CLASSIC = json.load(open(f'{RES}/classic_baselines.json'))
TSPLIB_OPT = {'eil51': 426, 'berlin52': 7542, 'st70': 675, 'eil76': 538, 'pr76': 108159, 'rat99': 1211,
              'kroA100': 21282, 'kroB100': 22141, 'kroC100': 20749, 'kroD100': 21294, 'kroE100': 22068,
              'rd100': 7910, 'eil101': 629, 'lin105': 14379, 'ch130': 6110, 'ch150': 6528}

def load(name):
    m = N.make_model(name.split('_')[0]); m.load_state_dict(torch.load(f'{BASE}/ckpt_v3/{name}_best.pt')); m.eval(); return m

def lkh(pts, runs):
    import elkai
    D = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))
    return elkai.DistanceMatrix((D * 1e6).round().astype(int).tolist()).solve_tsp(runs=runs)[:-1]

def length(p, t): q = p[t]; return float(np.linalg.norm(q - np.roll(q, -1, 0), axis=1).sum())

def nn_tour(pts):
    n = len(pts); left = set(range(1, n)); t = [0]
    while left:
        c = pts[t[-1]]; j = min(left, key=lambda k: ((pts[k] - c) ** 2).sum()); t.append(j); left.remove(j)
    return t

def stats(L, ref):
    L, ref = np.asarray(L, float), np.asarray(ref, float); r = L / ref - 1
    return {'gap': float(r.mean() * 100), 'exact': float((np.abs(L - ref) < 1e-4).mean() * 100), 'per_graph_gap': (r * 100).round(4).tolist()}

def polish(x, tours):
    xs = x.numpy().astype(np.float64); return np.array([length(p, N.two_opt(p, t)) for p, t in zip(xs, tours.tolist())])

def part_A(seeds):
    """TSP20, 1,000 test maps: greedy vs symmetry decoding vs sampling at equal rollouts, + 2-opt."""
    x = N.gen(1000, 20, 2026); ref = np.array(CLASSIC['20']['lkh']); out = {}
    for s in seeds:
        m = load(f'attn_loo_s{s}'); r = {}
        t0 = time.time(); Lg = N.greedy_eval(m, x).numpy(); r['greedy'] = {**stats(Lg, ref), 'ms': (time.time() - t0)}
        _, Tg = N.symmetric_greedy(m, x, aug=1, starts=False, return_tours=True)
        for nm, aug, st in [('aug8', 8, False), ('starts20', 1, True), ('sym160', 8, True)]:
            t0 = time.time(); L, T = N.symmetric_greedy(m, x, aug=aug, starts=st, return_tours=True)
            r[nm] = {**stats(L.numpy(), ref), 'ms': (time.time() - t0)}
            if nm == 'sym160': Tsym = T
        t0 = time.time(); r['greedy+2opt'] = {**stats(polish(x, Tg), ref), 'ms': time.time() - t0}
        t0 = time.time(); r['sym160+2opt'] = {**stats(polish(x, Tsym), ref), 'ms': time.time() - t0}
        vx = N.gen(100, 20, 999); vref = None
        for NS in [8, 160]:                                   # temperature chosen on validation maps, per budget
            tv = {}
            for T in [1.0, 1.5, 2.0, 2.5]:
                torch.manual_seed(0); tv[T] = N.sample_best(m, vx, NS, T=T, chunk=NS)[0].mean().item()
            Tb = min(tv, key=tv.get)
            torch.manual_seed(0); t0 = time.time(); Ls, _ = N.sample_best(m, x, NS, T=Tb, chunk=NS)
            r[f'sample{NS}'] = {**stats(Ls.numpy(), ref), 'ms': time.time() - t0, 'T': Tb, 'T_val': tv}
        for k in r: r[k]['ms_per_graph'] = r[k].pop('ms') / 1000 * 1000
        out[f'attn_loo_s{s}'] = r
        print(s, {k: round(v['gap'], 3) for k, v in r.items()}, {k: round(v['exact'], 1) for k, v in r.items()}, flush=True)
        json.dump(out, open(f'{OUT}/A.json', 'w'))

def part_A1280(seed=0, ng=200):
    """Sampling x1,280 on the first 200 maps (as in the deck), next to symmetry decoding on the same maps."""
    x = N.gen(1000, 20, 2026)[:ng]; ref = np.array(CLASSIC['20']['lkh'])[:ng]; m = load(f'attn_loo_s{seed}')
    torch.manual_seed(0); t0 = time.time(); Ls, allL = N.sample_best(m, x, 1280, T=2.5)
    r = {'sample1280': {**stats(Ls.numpy(), ref), 'ms_per_graph': (time.time() - t0) / ng * 1000}}
    curve = {N_: float(((allL[:, :N_].min(1).values.numpy() / ref) - 1).mean() * 100) for N_ in [1, 8, 32, 128, 160, 512, 1280]}
    r['sample_bestN'] = curve
    L, T = N.symmetric_greedy(m, x, 8, True, return_tours=True); r['sym160'] = stats(L.numpy(), ref)
    r['sym160+2opt'] = stats(polish(x, T), ref)
    json.dump(r, open(f'{OUT}/A1280_s{seed}.json', 'w')); print({k: (round(v['gap'], 3) if 'gap' in v else v) for k, v in r.items()})

def part_B(seeds, ng=200, sizes=(10, 30, 50, 100)):
    """Zero-shot to bigger maps (trained on TSP20 only): TSP50 and TSP100, first `ng` maps."""
    out = {}
    x100 = N.gen(ng // 2, 100, 2100); p100 = x100.numpy().astype(np.float64)
    ref100 = np.array([length(p, lkh(p, 3)) for p in p100])
    nn100 = np.array([length(p, N.two_opt(p, nn_tour(p))) for p in p100])
    tests = {n: (N.gen(1000, n, SETS[n])[:ng], np.array(CLASSIC[str(n)]['lkh'])[:ng], np.array(CLASSIC[str(n)]['nn2opt'])[:ng]) for n in sizes if n != 100}
    if 100 in sizes: tests[100] = (x100, ref100, nn100)
    out['classic'] = {n: {'lkh_mean': float(t[1].mean()), 'nn2opt_gap': float((t[2] / t[1] - 1).mean() * 100), 'maps': len(t[1])} for n, t in tests.items()}
    for s in seeds:
        m = load(f'attn_loo_s{s}'); r = {}
        for n, (x, ref, _) in tests.items():
            _, Tg = N.symmetric_greedy(m, x, 1, False, return_tours=True)
            t0 = time.time(); L, T = N.symmetric_greedy(m, x, 8, True, max_tours=8000, return_tours=True); dt = time.time() - t0
            r[n] = {'greedy': stats(N.tour_len(x, Tg).numpy(), ref)['gap'], 'sym': stats(L.numpy(), ref)['gap'],
                    'greedy+2opt': stats(polish(x, Tg), ref)['gap'], 'sym+2opt': stats(polish(x, T), ref)['gap'],
                    'sym_ms_per_graph': dt / len(x) * 1000}
        out[f'attn_loo_s{s}'] = r; print(s, r, flush=True)
        json.dump(out, open(f'{OUT}/B.json', 'w'))

def part_C(seeds):
    """Distribution shift: clustered TSP20 maps (3 clusters), model trained on uniform maps."""
    x = N.gen_clustered(1000, 20, 777); p = x.numpy().astype(np.float64)
    ref = np.array([length(q, lkh(q, 10)) for q in p]); nn2 = np.array([length(q, N.two_opt(q, nn_tour(q))) for q in p])
    out = {'classic': {'nn2opt_gap': float((nn2 / ref - 1).mean() * 100), 'lkh_mean': float(ref.mean())}}
    for s in seeds:
        m = load(f'attn_loo_s{s}')
        _, Tg = N.symmetric_greedy(m, x, 1, False, return_tours=True); L, T = N.symmetric_greedy(m, x, 8, True, return_tours=True)
        out[f'attn_loo_s{s}'] = {'greedy': stats(N.tour_len(x, Tg).numpy(), ref)['gap'], 'sym': stats(L.numpy(), ref)['gap'],
                                  'sym+2opt': stats(polish(x, T), ref)['gap']}
        print(s, out[f'attn_loo_s{s}'], flush=True)
    json.dump(out, open(f'{OUT}/C.json', 'w'))

def part_D(seeds):
    """Real-world benchmark: 16 TSPLIB instances (51-150 cities), lengths in TSPLIB integer metric vs proven optimum."""
    out = {}
    for f in sorted(glob.glob(f'{BASE}/data/tsplib/*.tsp')):
        name, pts = N.read_tsplib(f); P = np.array(pts); n = len(P)
        lo = P.min(0); sc = (P.max(0) - lo).max(); x = torch.tensor((P - lo) / sc, dtype=torch.float32).unsqueeze(0)
        opt = TSPLIB_OPT[name]; Dint = np.floor(np.sqrt(((P[:, None] - P[None]) ** 2).sum(-1)) + 0.5)
        r = {'n': n, 'opt': opt, 'nn2opt': tsplib_gap(P, N.two_opt(P, nn_tour(P), Dint), opt)}
        for s in seeds:
            m = load(f'attn_loo_s{s}')
            _, Tg = N.symmetric_greedy(m, x, 1, False, return_tours=True); _, T = N.symmetric_greedy(m, x, 8, True, return_tours=True)
            r[f's{s}'] = {'greedy': tsplib_gap(P, Tg[0].tolist(), opt), 'sym': tsplib_gap(P, T[0].tolist(), opt),
                          'sym+2opt': tsplib_gap(P, N.two_opt(P, T[0].tolist(), Dint), opt)}
        out[name] = r; print(name, n, r, flush=True)
        json.dump(out, open(f'{OUT}/D.json', 'w'))

def tsplib_gap(P, t, opt): return (N.tsplib_len(P, t) / opt - 1) * 100

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--part'); ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--threads', type=int, default=1); a = ap.parse_args(); torch.set_num_threads(a.threads)
    {'A': lambda: part_A(a.seeds), 'A1280': lambda: part_A1280(a.seeds[0]), 'B': lambda: part_B(a.seeds),
     'C': lambda: part_C(a.seeds), 'D': lambda: part_D(a.seeds)}[a.part]()
