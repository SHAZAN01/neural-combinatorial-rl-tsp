# Neural Combinatorial Optimization with RL — TSP

> **Project website (live dashboard + demo):** https://shazan01.github.io/neural-combinatorial-rl-tsp/ · **3-minute Colab demo:** [`final/demo_colab.ipynb`](https://colab.research.google.com/github/SHAZAN01/neural-combinatorial-rl-tsp/blob/main/final/demo_colab.ipynb) · **Slides:** [`final/541_final_presentation_Zardosht_Mohammed.pdf`](final/541_final_presentation_Zardosht_Mohammed.pdf)


**Saina Zardosht & Shazan Ansar Mohammed · CSC541 · Dr. Bin Tang**

Paper: *Neural Combinatorial Optimization with Reinforcement Learning*
(Bello, Pham, Le, Norouzi, Bengio · Google Brain · [arXiv:1611.09940](https://arxiv.org/abs/1611.09940)).

The task is the Traveling Salesman Problem: visit every city once, return home, and keep the route as short as possible.
A neural network learns to build routes by trial and error (reinforcement learning).

| | Midterm | Final project |
|---|---|---|
| Goal | Reproduce the paper | Find out what actually makes it work |
| Model | LSTM pointer network (paper) | LSTM pointer network **and** Transformer (Kool et al., 2019) |
| Baselines | Critic vs moving average | Critic vs moving average vs leave-one-out |
| Seeds | 1 per method | 3 per method |
| Test-time search | Greedy, sampling | Greedy, sampling, Active Search |
| Map sizes | 20 cities | Trained on 20, tested on 10 / 20 / 30 / 50 |
| Slides | `541_Midterm_research_ppt_Zardosht_Mohammed.pdf` | `final/541_final_presentation_Zardosht_Mohammed.pdf` |

## Final project v3 (December 2026): fair critic, POMO, symmetry decoding, real maps

**Slides:** [`final/541_final_presentation_Zardosht_Mohammed.pdf`](541_final_presentation_Zardosht_Mohammed.pdf) · **Demo video (5 min):** add your link here · **Run it on an A100:** [Open in Colab](https://colab.research.google.com/github/SHAZAN01/neural-combinatorial-rl-tsp/blob/main/final/final_A100_study.ipynb)

### What is new in v3
| | v2 (CPU study) | v3 |
|---|---|---|
| Critic | the paper's LSTM critic, also for the Transformer actor (a confound) | **critic with the actor's own Transformer encoder** |
| Baselines | moving average, critic, leave-one-out | + **POMO multi-start** (Kwon et al. 2020), + **greedy rollout** (Kool et al. 2019, A100 notebook) |
| Decoding | greedy, sampling, Active Search | + **symmetry decoding**: 8 rotations/mirrors × every start city, + 2-opt polish |
| Test maps | uniform random | + clustered maps, + **16 real TSPLIB instances** (berlin52, kroA100, ...) vs proven optima |
| Statistics | mean ± sd | + Welch t-tests over seeds, per-map Wilcoxon, **measured gradient noise** per baseline |
| Checks | none | `test_ncorl3.py`: v3 = v2 bit for bit on old settings, symmetries preserve length, valid tours, unbiased baseline |
| Scale | 800 steps × 256 tours | `final_A100_study.ipynb`: 5,000 or 20,000 steps × 512 tours, 29 runs in parallel on one A100 |

### v3 results (TSP20, 1,000 test maps, gap to LKH, mean of 3 seeds, 800 steps × 256 tours on a 2-core CPU)
| Method (Transformer + leave-one-out) | Tours per map | Gap | Maps solved exactly |
|---|---|---|---|
| Greedy | 1 | 5.15% ± 0.57 | 6% |
| Best of 8 samples (T tuned on validation) | 8 | 3.43% ± 0.51 | 12% |
| **8 symmetric views** (rotations/mirrors), greedy | 8 | 1.25% ± 0.17 | 28% |
| Every start city, greedy | 20 | 3.44% ± 0.45 | 11% |
| Best of 160 samples | 160 | 1.66% ± 0.30 | 28% |
| **8 views × every start city** | 160 | 0.75% ± 0.06 | 41% |
| Greedy + 2-opt | 1 | 1.69% ± 0.10 | 39% |
| **8 views × every start city + 2-opt** | 160 | 0.39% ± 0.02 | 66% |
| Classic nearest neighbour + 2-opt | – | 2.27% | – |

Baselines (greedy gap, best validation checkpoint, 3 seeds): leave-one-out **5.15% ± 0.57** (re-trained bit for bit) · fair Transformer critic 6.50% ± 0.39 (paper's LSTM critic: 7.82%, p = 0.013) · POMO 6.87% ± 0.53 greedy, but **0.46%** with symmetric multi-start decoding (leave-one-out: 0.75%).

Real maps (16 TSPLIB instances, 51–150 cities, model trained on random 20-city maps only): greedy 38% → symmetric + 2-opt **8.1%** vs nearest neighbour + 2-opt 6.1% (ours better on 5 of 16). Clustered 20-city maps: symmetric + 2-opt 1.04% vs NN + 2-opt 1.75%. Size, not realism, is the limit.

### Files (v3)
- `ncorl3.py` – models, 6 baselines, symmetry decoding, gradient-noise probe, TSPLIB reader (v2 results reproduce bit for bit)
- `test_ncorl3.py` – automated checks (about 40 s on a CPU)
- `final_A100_study.ipynb` – the whole study at 25% or 100% of the midterm budget on one Colab A100 (presets `tiny` / `fast` / `full`); prints one `REPORT` line
- `study_v3.py`, `eval_arms.py`, `fig_symmetry.py` – the CPU analyses behind the v3 slides
- `results/v3/` – every number in the v3 slides (JSON), training logs · `ckpt_v3/` – trained checkpoints · `data/tsplib/` – the 16 TSPLIB instances
- `demo_colab.ipynb` – 3-minute live demo on Colab (uses the checkpoints in `ckpt_v3/`)
- `run_local.py` – the same demo on your own laptop: Apple-silicon GPU (MPS), NVIDIA GPU or CPU, about 1–2 minutes
- `../docs/index.html` – the project website (GitHub Pages)
- `set_video_link.py` – puts the demo-video link into the deck and the website

### Reproduce
```bash
pip install torch numpy scipy elkai matplotlib
python final/test_ncorl3.py                      # all checks pass
python final/ncorl3.py --arch attn --baseline loo --seed 0 --steps 800 --tours 256 --outdir final   # one CPU run, ~10 min
```

---

## Final project v2 (folder `final/`)

### Research questions
1. **Baseline:** which REINFORCE baseline works best: moving average, the paper's critic, or leave-one-out?
2. **Architecture:** LSTM pointer network or Transformer, with the same training budget?
3. **Search:** how should extra test-time compute be spent: sampling or Active Search?
4. **Generalization:** does a model trained on 20 cities work on 50? Does the order of the input cities matter?

### Setup
- Same 1,000 TSP20 test maps as the midterm (LKH = 3.845), plus new TSP10/30/50 test sets.
- Every run: 800 steps × 256 routes (204,800 training routes, about 2% of the midterm budget), learning rate 1e-3.
- 3 seeds per setting. Checkpoint, sampling temperature and Active Search learning rate chosen on validation maps only.
- Main study on a 2-core CPU. Full rerun on a Google Colab GPU (Tesla T4) with the same code, maps and seeds.

### Results (gap to LKH on TSP20, lower is better)

| Result | CPU study | Colab T4 rerun |
|---|---|---|
| LKH reference length (TSP20) | 3.845 | 3.845 (exact) |
| NN + 2-opt (classic) | 2.3% | 2.3% (exact) |
| Transformer + leave-one-out (greedy) | **5.2% ± 0.6** | **5.1% ± 0.2** |
| Transformer + critic | 7.8% ± 0.4 | 7.2% ± 0.6 |
| Transformer + moving average | 7.5% ± 0.3 | 6.9% ± 0.4 |
| LSTM pointer network, same budget | 93.9% | 93.1% |
| TSP50: trained on 20 / trained on 50 | 17.8% / 14.2% | 17.8% / 16.2% |
| Route changes when city order is shuffled: LSTM / Transformer | 99.9% / 0% | 100% / 0% |
| Sampling 1,280 routes: gap / maps solved exactly | 0.64% / 51% | 0.89% / 48% |
| Active Search vs sampling (same 7,680 routes, 30 maps) | 0.30% vs 0.46% | 0.58% vs 0.62% |

### Findings
1. **Architecture matters most.** The Transformer reached 5.2% with 50× less training than our midterm LSTM needed for 4.6%. With the same small budget, the LSTM was still 94% off.
2. **Leave-one-out is the best baseline.** It beat the critic and was the most stable. The critic did not beat the moving average on the Transformer, so the midterm's "critic halves the gap" did not hold here.
3. **Sampling is cheap quality.** 1,280 samples bring the gap below 1%, beating classic 2-opt. Active Search gave only a small gain that did not hold on the rerun, at 3–4× the time.
4. **Bigger maps need bigger budgets.** On 50 cities, classic 2-opt (4.4%) still wins at our budget.
5. **Order invariance.** The Transformer gives the same route for any input order; the LSTM does not.

![Same cities, three input orders: LSTM routes change, Transformer routes do not](final/figs/order_demo.png)

### Limitations
Small compute budget (the LSTM had not converged); 3 seeds; one learning rate (1e-3) for both models, which made the Transformer's training spiky; sampling on 200 test maps and Active Search on 30; LKH is near-optimal, not proven optimal; random uniform maps only.

### Files
- `final/ncorl2.py`: LSTM pointer network, Transformer model, three baselines, training and evaluation
- `final/final_crosscheck.ipynb`: full study in one Colab notebook, with the outputs of our T4 rerun. Set `STEPS = 20000` in cell 2 for midterm-scale training.
- `final/results/`: all numbers (CPU study summary, per-run training logs, Colab rerun report)
- `final/figs/`: figures used in the slides

### Run
Open `final/final_crosscheck.ipynb` in Google Colab, choose a GPU runtime, and run all cells (about 20–40 minutes). The last cell prints a one-line report.

---

## Midterm (files in the top folder)

Reproduction in PyTorch 2 on one NVIDIA A100 (Google Colab Pro): critic vs moving average on TSP20, one seed each.

| Method | Avg length | Gap |
|---|---|---|
| LKH (near-optimal) | 3.845 | 0.0% |
| RL sampling ×1280, T=2 · critic | 3.908 | 1.6% |
| NN + 2-opt | 3.946 | 2.6% |
| RL greedy · critic | 4.020 | 4.6% |
| RL greedy · moving average | 4.191 | 9.0% |
| Nearest neighbour | 4.496 | 16.9% |

![Midterm training curves](fig_curve_modern.png)

Files: `ncorl.py` (model and training), `541_midterm_experiment.ipynb` (Colab notebook), `tsp20_table.csv` and `tsp20_hist_*.json` (results), `fig_*.png` (figures).

---

## Credits
Paper and original figures: Bello et al., 2017. Transformer model: Kool, van Hoof, Welling, *Attention, Learn to Solve Routing Problems!* (ICLR 2019). Leave-one-out baseline: Kool et al., *Buy 4 REINFORCE Samples, Get a Baseline for Free!* (2019). Reference implementation: [pemami4911/neural-combinatorial-rl-pytorch](https://github.com/pemami4911/neural-combinatorial-rl-pytorch) (MIT). Code and analysis were prepared with help from an AI assistant (Claude).
