# Neural Combinatorial Optimization with RL — TSP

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
| Slides | `541_Midterm_research_ppt_Zardosht_Mohammed.pdf` | `final/541_Final_research_ppt_Zardosht_Mohammed.pdf` |

---

## Final project (folder `final/`)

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
