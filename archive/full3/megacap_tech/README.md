# megacap_tech, run `full3`

Started 2026-11-28T15:52:39, data `bench_data/real/megacap_tech` (real). Collected 2026-11-29T18:04:59. Only files written after the start are included.

> **Warning:** fatnarwhal_quant not importable: hedging columns will be empty (pip install -e <fatnarwhal-quant>)

## Models

| model | status | min | label | params | train s | gen s | log | last error |
|---|---|---|---|---|---|---|---|---|
| ar_diffusion | ok | 23.9 | ar_diffusion | 1,373,121 | 59 | 730.8 | [log](logs/ar_diffusion.log) |  |
| ar_token | ok | 6.2 | ar_token256q_mean | 122,304 | 24 | 190.4 | [log](logs/ar_token.log) |  |

## Leaderboard

| model | crps_mean | coverage90 | exceed_1pct | exceed_5pct | qlike | worst |payoff bias t| |
|---|---|---|---|---|---|---|
| ar_token256q_mean | 0.0462 | 0.91 | 0.00409 | 0.04499 | -3.956 | 2.7 |
| ar_diffusion | 0.0465 | 0.9264 | 0.005112 | 0.03681 | -3.909 | 5.8 |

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

**loss_ar_diffusion**

![loss_ar_diffusion.png](figs/loss_ar_diffusion.png)

**loss_ar_token**

![loss_ar_token.png](figs/loss_ar_token.png)

## Simulated paths

**paths_ar_diffusion**

![paths_ar_diffusion.png](figs/paths_ar_diffusion.png)

**paths_ar_token256q_mean**

![paths_ar_token256q_mean.png](figs/paths_ar_token256q_mean.png)

