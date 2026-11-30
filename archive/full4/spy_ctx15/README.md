# spy_ctx15, run `full4`

Started 2026-11-30T17:01:12, data `bench_data/real/spy_ctx15` (real). Collected 2026-11-30T17:18:47. Only files written after the start are included.

> **Warning:** fatnarwhal_quant not importable: hedging columns will be empty (pip install -e <fatnarwhal-quant>)

## Models

| model | status | min | label | params | train s | gen s | log | last error |
|---|---|---|---|---|---|---|---|---|
| bsm | ok | 0.6 | baseline_bsm | 0 | 0 | 0.7 | [log](logs/bsm.log) |  |
| rnade | ok | 12.9 | a3_rnade | 36,429 | 652 | 4.6 | [log](logs/rnade.log) |  |
| pure_diffusion | ok | 3.7 | a6_pure_diffusion | 3,903,508 | 19 | 35.8 | [log](logs/pure_diffusion.log) |  |

## Leaderboard

| model | crps_mean | coverage90 | exceed_1pct | exceed_5pct | qlike | worst |payoff bias t| |
|---|---|---|---|---|---|---|
| baseline_bsm | 0.01993 | 0.8798 | 0.01717 | 0.05579 | -5.777 | 2.5 |
| a6_pure_diffusion | 0.02039 | 0.897 | 0.004292 | 0.08155 | -5.711 | 5.9 |
| a3_rnade | 0.0215 | 0.8712 | 0 | 0.06009 | -5.617 | 10.7 |

## Comparison

**backtest_pit**

![backtest_pit.png](figs/backtest_pit.png)

**backtest_summary**

![backtest_summary.png](figs/backtest_summary.png)

**market_by_moneyness**

![market_by_moneyness.png](figs/market_by_moneyness.png)

**market_smiles**

![market_smiles.png](figs/market_smiles.png)

**terminal_distributions**

![terminal_distributions.png](figs/terminal_distributions.png)

## Training curves

**loss_all**

![loss_all.png](figs/loss_all.png)

**loss_pure_diffusion**

![loss_pure_diffusion.png](figs/loss_pure_diffusion.png)

**loss_rnade**

![loss_rnade.png](figs/loss_rnade.png)

## Simulated paths

**paths_a3_rnade**

![paths_a3_rnade.png](figs/paths_a3_rnade.png)

**paths_a6_pure_diffusion**

![paths_a6_pure_diffusion.png](figs/paths_a6_pure_diffusion.png)

**paths_baseline_bsm**

![paths_baseline_bsm.png](figs/paths_baseline_bsm.png)

