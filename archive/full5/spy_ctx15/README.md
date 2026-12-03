# spy_ctx15, run `full5`

Started 2026-12-02T18:10:33, data `bench_data/real/spy_ctx15` (real). Collected 2026-12-02T20:10:49. Only files written after the start are included.

> **Warning:** fatnarwhal_quant not importable: hedging columns will be empty (pip install -e <fatnarwhal-quant>)

## Models

| model | status | min | label | params | train s | gen s | log | last error |
|---|---|---|---|---|---|---|---|---|
| bsm | ok | 0.8 | baseline_bsm | 0 | 0 | 0.7 | [log](logs/bsm.log) |  |
| bootstrap | ok | 0.8 | baseline_bootstrap | 0 | 0 | 0.4 | [log](logs/bootstrap.log) |  |
| garch | ok | 0.8 | baseline_garch | 4 | 0 | 2.5 | [log](logs/garch.log) |  |
| ar_diffusion | ok | 29.2 | ar_diffusion | 1,369,985 | 61 | 512.0 | [log](logs/ar_diffusion.log) |  |
| ar_token | ok | 6.1 | ar_token256q_mean | 119,168 | 19 | 57.4 | [log](logs/ar_token.log) |  |
| rnade | ok | 12.6 | a3_rnade | 36,429 | 651 | 3.4 | [log](logs/rnade.log) |  |
| gan | ok | 9.0 | a4_gan | 281,364 | 332 | 3.6 | [log](logs/gan.log) |  |
| sde_gan | ok | 12.1 | a5_sde_gan | 188,385 | 574 | 19.3 | [log](logs/sde_gan.log) |  |
| pure_diffusion | ok | 10.9 | a6_pure_diffusion | 3,903,508 | 20 | 113.2 | [log](logs/pure_diffusion.log) |  |
| path_flow_t | ok | 3.0 | a7_path_flow_t | 932,672 | 14 | 5.8 | [log](logs/path_flow_t.log) |  |
| kian_rnade | ok | 1.9 | a3k_kian_rnade | 7,621 | 67 |  | [log](logs/kian_rnade.log) |  |
| kian_rnade_s1 | ok | 3.3 | a3k_kian_rnade_s1 | 7,621 | 75 |  | [log](logs/kian_rnade_s1.log) |  |
| kian_rnade_s2 | ok | 3.6 | a3k_kian_rnade_s2 | 7,621 | 59 |  | [log](logs/kian_rnade_s2.log) |  |
| rnade_s1 | ok | 13.1 | a3_rnade_s1 | 36,429 | 676 | 2.8 | [log](logs/rnade_s1.log) |  |
| rnade_s2 | ok | 12.6 | a3_rnade_s2 | 36,429 | 652 | 4.3 | [log](logs/rnade_s2.log) |  |

## Leaderboard

| model | crps_mean | coverage90 | exceed_1pct | exceed_5pct | qlike | worst |payoff bias t| |
|---|---|---|---|---|---|---|
| ar_diffusion | 0.01983 | 0.9013 | 0 | 0.03433 | -5.553 | 5.6 |
| baseline_garch | 0.01993 | 0.9185 | 0 | 0.03863 | -5.677 | 7.5 |
| baseline_bsm | 0.01993 | 0.8798 | 0.01717 | 0.05579 | -5.777 | 2.5 |
| a6_pure_diffusion | 0.02039 | 0.897 | 0.004292 | 0.08155 | -5.711 | 5.9 |
| ar_token256q_mean | 0.02064 | 0.9614 | 0 | 0.01288 | -5.472 | 11.2 |
| a3k_kian_rnade_s2 | 0.02116 | 0.9142 | 0 | 0.008584 | -5.553 | 11.5 |
| a3k_kian_rnade | 0.02123 | 0.9013 | 0 | 0.01717 | -5.592 | 10.7 |
| a3k_kian_rnade_s1 | 0.02129 | 0.9013 | 0 | 0.008584 | -5.558 | 12.0 |
| a7_path_flow_t | 0.02137 | 0.8412 | 0.008584 | 0.09442 | -5.229 | 1.3 |
| a3_rnade | 0.0215 | 0.8712 | 0 | 0.06009 | -5.617 | 10.7 |
| a3_rnade_s2 | 0.02167 | 0.8884 | 0 | 0.05579 | -5.61 | 11.4 |
| a3_rnade_s1 | 0.02172 | 0.8927 | 0 | 0.06009 | -5.634 | 10.4 |
| baseline_bootstrap | 0.02984 | 0.7167 | 0.07725 | 0.1845 | -5.757 | 5.6 |
| a4_gan | 0.03365 | 0.2017 | 0.4893 | 0.5236 | 33.49 | 3.5 |
| a5_sde_gan | 0.03444 | 0.2017 | 0.4592 | 0.5365 | 17.3 | 2.1 |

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

**loss_kian_rnade**

![loss_kian_rnade.png](figs/loss_kian_rnade.png)

**loss_kian_rnade_s1**

![loss_kian_rnade_s1.png](figs/loss_kian_rnade_s1.png)

**loss_kian_rnade_s2**

![loss_kian_rnade_s2.png](figs/loss_kian_rnade_s2.png)

**loss_path_flow_t**

![loss_path_flow_t.png](figs/loss_path_flow_t.png)

**loss_pure_diffusion**

![loss_pure_diffusion.png](figs/loss_pure_diffusion.png)

**loss_rnade**

![loss_rnade.png](figs/loss_rnade.png)

**loss_rnade_s1**

![loss_rnade_s1.png](figs/loss_rnade_s1.png)

**loss_rnade_s2**

![loss_rnade_s2.png](figs/loss_rnade_s2.png)

**loss_sde_gan**

![loss_sde_gan.png](figs/loss_sde_gan.png)

## Simulated paths

**paths_a3_rnade**

![paths_a3_rnade.png](figs/paths_a3_rnade.png)

**paths_a3_rnade_s1**

![paths_a3_rnade_s1.png](figs/paths_a3_rnade_s1.png)

**paths_a3_rnade_s2**

![paths_a3_rnade_s2.png](figs/paths_a3_rnade_s2.png)

**paths_a3k_kian_rnade**

![paths_a3k_kian_rnade.png](figs/paths_a3k_kian_rnade.png)

**paths_a3k_kian_rnade_s1**

![paths_a3k_kian_rnade_s1.png](figs/paths_a3k_kian_rnade_s1.png)

**paths_a3k_kian_rnade_s2**

![paths_a3k_kian_rnade_s2.png](figs/paths_a3k_kian_rnade_s2.png)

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

