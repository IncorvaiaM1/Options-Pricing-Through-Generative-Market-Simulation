# spy, run `full3`

Started 2026-11-28T16:22:35, data `bench_data/real/spy` (real). Collected 2026-11-29T18:15:54. Only files written after the start are included.

> **Warning:** fatnarwhal_quant not importable: hedging columns will be empty (pip install -e <fatnarwhal-quant>)

## Models

| model | status | min | label | params | train s | gen s | log | last error |
|---|---|---|---|---|---|---|---|---|
| bsm | ok | 0.1 | baseline_bsm | 0 | 0 | 0.7 | [log](logs/bsm.log) |  |
| bootstrap | ok | 0.2 | baseline_bootstrap | 0 | 0 | 0.6 | [log](logs/bootstrap.log) |  |
| garch | ok | 0.3 | baseline_garch | 4 | 0 | 3.9 | [log](logs/garch.log) |  |
| ar_diffusion | ok | 10.4 | ar_diffusion | 1,373,121 | 60 | 176.6 | [log](logs/ar_diffusion.log) |  |
| ar_token | ok | 2.4 | ar_token256q_mean | 122,304 | 22 | 47.2 | [log](logs/ar_token.log) |  |
| rnade | ok | 26.8 | a3_rnade | 87,340 | 1,495 | 4.0 | [log](logs/rnade.log) |  |
| gan | ok | 7.6 | a4_gan | 293,908 | 276 | 4.1 | [log](logs/gan.log) |  |
| sde_gan | ok | 8.6 | a5_sde_gan | 194,657 | 471 | 13.6 | [log](logs/sde_gan.log) |  |
| pure_diffusion | ok | 1.8 | a6_pure_diffusion | 3,916,052 | 19 | 37.7 | [log](logs/pure_diffusion.log) |  |
| path_flow_t | ok | 0.7 | a7_path_flow_t | 938,944 | 14 | 6.2 | [log](logs/path_flow_t.log) |  |

## Leaderboard

| model | crps_mean | coverage90 | exceed_1pct | exceed_5pct | qlike | worst |payoff bias t| |
|---|---|---|---|---|---|---|
| baseline_garch | 0.01987 | 0.9099 | 0 | 0.04721 | -5.689 | 4.2 |
| baseline_bsm | 0.02059 | 0.867 | 0.01717 | 0.05579 | -5.537 | 3.1 |
| ar_diffusion | 0.02065 | 0.8927 | 0.004292 | 0.03863 | -5.429 | 5.8 |
| ar_token256q_mean | 0.02076 | 0.9571 | 0 | 0.008584 | -5.465 | 7.0 |
| a6_pure_diffusion | 0.02093 | 0.8712 | 0 | 0.06009 | -5.648 | 4.0 |
| a3_rnade | 0.02111 | 0.824 | 0 | 0.06867 | -5.428 | 11.5 |
| a7_path_flow_t | 0.02154 | 0.8455 | 0.004292 | 0.07296 | -3.399 | 3.9 |
| baseline_bootstrap | 0.02361 | 0.8455 | 0.03433 | 0.07296 | -5.54 | 2.7 |
| a4_gan | 0.03722 | 0.08155 | 0.5494 | 0.5751 | 168.8 | 2.3 |
| a5_sde_gan | 0.03821 | 0.1502 | 0.4979 | 0.5494 | 37.17 | 2.8 |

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

**loss_gan**

![loss_gan.png](figs/loss_gan.png)

**loss_path_flow_t**

![loss_path_flow_t.png](figs/loss_path_flow_t.png)

**loss_pure_diffusion**

![loss_pure_diffusion.png](figs/loss_pure_diffusion.png)

**loss_rnade**

![loss_rnade.png](figs/loss_rnade.png)

**loss_sde_gan**

![loss_sde_gan.png](figs/loss_sde_gan.png)

## Simulated paths

**paths_a3_rnade**

![paths_a3_rnade.png](figs/paths_a3_rnade.png)

**paths_a4_gan**

![paths_a4_gan.png](figs/paths_a4_gan.png)

**paths_a5_sde_gan**

![paths_a5_sde_gan.png](figs/paths_a5_sde_gan.png)

**paths_a6_pure_diffusion**

![paths_a6_pure_diffusion.png](figs/paths_a6_pure_diffusion.png)

**paths_a7_path_flow_t**

![paths_a7_path_flow_t.png](figs/paths_a7_path_flow_t.png)

**paths_ar_diffusion**

![paths_ar_diffusion.png](figs/paths_ar_diffusion.png)

**paths_ar_token256q_mean**

![paths_ar_token256q_mean.png](figs/paths_ar_token256q_mean.png)

**paths_baseline_bootstrap**

![paths_baseline_bootstrap.png](figs/paths_baseline_bootstrap.png)

**paths_baseline_bsm**

![paths_baseline_bsm.png](figs/paths_baseline_bsm.png)

**paths_baseline_garch**

![paths_baseline_garch.png](figs/paths_baseline_garch.png)

