# Options Pricing Through Generative Market Simulation

ECE 6257 (Generative and Geometric Deep Learning) final project, Georgia Tech, Fall 2026.
Kian Chakamian, Michael Incorvaia, Yosep Rhe, Rajan Sandhu.

We train generative models on historical SPY returns, have each one simulate thousands of possible futures, and
price options from those simulations by Monte Carlo (the discounted average payoff). Every model goes through the
same pipeline, so the comparison is about the models and nothing else. We score them against exact prices on
synthetic markets, against real SPY option prices from [Massive](https://massive.com), and against what each option
actually paid at expiry.

## Main results

Every model on identical inputs: 150,053 traded SPY calls and puts with 10 to 20 trading days to expiry, test year
Nov 2025 to Oct 2026, 15-day context, risk-neutral pricing. Ranges are over three seeds.

| Model | Price MAE vs market ($) | Implied-vol error (vol pts) | 90% band hit rate |
|---|---|---|---|
| Kian's RNADE | **0.90 to 0.94** | **1.89 to 2.01** | 0.90 to 0.91 |
| Our RNADE | 1.09 to 1.13 | 2.46 to 2.59 | 0.87 to 0.89 |
| Pure diffusion | 1.11 | 2.73 | 0.90 |
| AR transformer + diffusion head | 1.17 | 2.81 | 0.90 |
| GARCH(1,1)-t | 1.25 | 3.39 | 0.92 |
| AR transformer + token head | 1.34 | 3.59 | 0.96 |
| Black-Scholes at realized vol | 1.47 | 4.19 | 0.88 |
| Bootstrap | 1.51 | 4.41 | 0.72 |
| GANs (conditional, neural SDE) | 2.75 to 2.80 | 11.2 to 12.3 | 0.20 |

- **A small RNADE prices SPY options best** and is the only model whose error stays flat across strikes, so it
  gets the market's skew right; Black-Scholes badly underprices puts.
- **The learned drift has to go.** Priced from raw simulated paths, the generative models carry SPY's historical
  upward drift, overprice calls by $2.60 to $6.30, and lose to GARCH and Black-Scholes. Rescaled to the
  risk-neutral forward, the same samples win again (`archive/full6`).
- **Diffusion heads need data.** On synthetic markets with exact prices, the diffusion head beats the token head at
  200k training windows (stressed-wing error 1.13 vs 1.57 vol pts) but loses at 20k.
- **The GANs failed** on the small real datasets (about 2,000 windows); their 90% bands caught about 20% of
  real outcomes.

Full write-up: [`docs/writeup/writeup.pdf`](docs/writeup/writeup.pdf). One-page summaries:
[`docs/onepager/onepager.pdf`](docs/onepager/onepager.pdf) and
[`docs/onepager/stats_tables.pdf`](docs/onepager/stats_tables.pdf).

## Models

| Name in scripts | Model | Code |
|---|---|---|
| `bsm`, `bootstrap`, `garch` | Black-Scholes at realized vol, historical bootstrap, GARCH(1,1) with Student-t noise | `starters/a0_baselines.py` |
| `rnade` | RNADE, a mixture-density autoregressive model (PyTorch) | `starters/a3_rnade.py` |
| `kian_rnade` | Kian's RNADE as in his notebook: 16 hidden units, 3 components, % changes, full-batch training, early stopping | `starters/a3k_kian_rnade.py` |
| `ar_token` | causal transformer predicting the next return as one of 256 quantile bins (JAX) | `ardiff/` |
| `ar_diffusion` | the same transformer with a per-step diffusion head (JAX) | `ardiff/` |
| `pure_diffusion` | one DDPM over the whole future path, conditioned on the context | `starters/a6_pure_diffusion.py` |
| `path_flow`, `path_flow_t` | conditional RealNVP flow over the path (Gaussian or Student-t base) | `starters/a7_path_flow.py` |
| `gan` | conditional WGAN-GP, MLP generator, GRU critic | `starters/a4_gan.py` |
| `sde_gan` | neural SDE generator trained as a WGAN-GP (after Kidger et al., 2021) | `starters/a5_sde_gan.py` |

`starters/` also holds Track B, an exploratory set of option-surface models (`bench/surfaces.py`,
`bench/trackB.py`) that is not part of the paper; see `starters/README.md`.

## Setup

```bash
pip install -r requirements.txt      # install the CUDA build of JAX for your GPU if you train the JAX models on one
```

Option data comes from Massive. Keys never go in the repo; put them in `~/.massive/keys` (one `MASSIVE_API_KEY=...`
line, `chmod 600`), which `bench/massive.py` reads itself.

## Reproducing the results

All commands run from the repo root. Generated data goes to `bench_data/`, model outputs to `runs/`, scores to
`results/`, figures to `figs/`; all of those are git-ignored.

**Synthetic markets (exact truth).**
```bash
python -m bench.trackA export --out bench_data/A128 --n_train 200000 --n_eval 128
bash scripts/run_model.sh ar_diffusion bench_data/A128
SEED=1 bash scripts/run_model.sh ar_diffusion bench_data/A128          # another seed, kept apart
python scripts/subsample_train.py --src bench_data/A128 --out bench_data/A128_n20k --n_train 20000   # data-size sweep
bash scripts/report.sh bench_data/A128                                 # tables and figures
```

**SPY, every model on the same data** (needs internet for the data step, then a GPU, about 2 hours on an H100).
```bash
bash scripts/round3_data.sh                                            # SPY prices and Massive SPY options
python -m bench.real export --raw bench_data/real_raw/spy --out bench_data/real/spy_ctx15 \
  --train_end 2024-11-25 --val_end 2025-11-25 --eval_stride 1 --ctx_len 15
python -m bench.massive build --export bench_data/real/spy_ctx15 --raw bench_data/massive_raw_spy \
  --out bench_data/market/massive_spy_ctx15
bash scripts/round4_same_data.sh                                       # all models, Kian's evaluation, archive/full5
bash scripts/round5_original.sh                                        # Kian's original 119k calls, 30-day horizon, archive/full6
```
`round4` and `round5` need Kian's priced option CSVs (`KIAN_CSV=...` / `KIAN_ORIG_CSV=...`); they define the option
rows of his evaluation.

**One model on any data.**
```bash
bash scripts/run_model.sh <model> <data_dir>
MARKET=bench_data/market/massive_spy bash scripts/run_model.sh garch bench_data/real/spy    # also price real options
QUICK=1 bash scripts/run_model.sh rnade bench_data/A                                       # tiny settings, plumbing check
```
Each run trains, generates 8,192 paths per evaluation context, scores, and plots. Other tickers:
`bash scripts/real_data_setup.sh megacap_tech` (presets in `bench/real.py`).

**Scoring and tables.**
```bash
python -m bench.kian_eval full --eval bench_data/kian_eval_ctx15 --runs runs/spy_ctx15 --out <dir>   # full price statistics
python -m bench.kian_eval latex --eval bench_data/kian_eval_ctx15 --results "results/spy_ctx15/kian/*.json" \
  --market "results/spy_ctx15/market/*.json"                                                        # paper table
python -m bench.r2 archive/full5/spy_ctx15                                                           # implied-vol R^2
```

`notebooks/run_all.ipynb` runs the same pipeline from notebook cells with live loss curves.

## Adding a model

Any model in any framework plugs in by writing `samples.npy` with shape `[E, N, H]`: future daily log returns for
the `E` rows of `<data_dir>/eval_ctx.npy`, `N` paths each. Training windows are in `<data_dir>/train.npy`
(context days first, then the future days). Score with `python -m bench.trackA score` on synthetic data or
`python -m bench.backtest` and `python -m bench.market compare` on real data.

## Archived runs

Every full run is kept in `archive/<tag>/<data>/` with each model's full log, loss curves, scores, figures, the git
hash, `git.diff` and `pip freeze`. Each folder's `README.md` lists every model's status and figures.

| Run | Contents |
|---|---|
| `full1` | first synthetic run, every model |
| `full2` | synthetic, 200k windows, 3 seeds of the AR models; megacap tech stocks |
| `full3` | data-size sweep (20k, 50k, 200k); megacap with regularized AR models; SPY with a 64-day context |
| `full4` | SPY with a 15-day context (context-length ablation) |
| `full5` | SPY, every model on the same data, Kian's RNADE included, scored with his evaluation too |
| `full6` | Kian's original option set (119k calls, 10 to 30 days), real-world and risk-neutral pricing |

## Layout

```
bench/       data export, scoring, plots, Massive option data, archive, evaluation tables
ardiff/      AR transformer with token or diffusion head (JAX)
starters/    baselines, RNADEs, diffusion, flow, GANs (Track A); Track B surface models
scripts/     run_model.sh, report.sh, data and full-run drivers
notebooks/   run_all.ipynb
tests/       diffusion sampler check
docs/        write-up, one-pagers, project pitch
archive/     every full run's logs, scores and figures
```

`ECE_6257_Final_Project.ipynb` is the team's original RNADE notebook from the project pitch.

## License

MIT, see `LICENSE`.
