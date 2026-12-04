# spy_ctx15_h30, run `full6`

Started 2026-12-03T14:33:44, data `bench_data/real/spy_ctx15_h30` (real). Collected 2026-12-03T16:08:59. Only files written after the start are included.

> **Warning:** fatnarwhal_quant not importable: hedging columns will be empty (pip install -e <fatnarwhal-quant>)

## Models

| model | status | min | label | params | train s | gen s | log | last error |
|---|---|---|---|---|---|---|---|---|
| bsm | ok | 0.6 | baseline_bsm | 0 | 0 | 0.9 | [log](logs/bsm.log) |  |
| bootstrap | ok | 0.5 | baseline_bootstrap | 0 | 0 | 0.6 | [log](logs/bootstrap.log) |  |
| garch | ok | 0.6 | baseline_garch | 4 | 0 | 3.6 | [log](logs/garch.log) |  |
| ar_diffusion | ok | 9.1 | ar_diffusion | 1,370,625 | 38 | 217.2 | [log](logs/ar_diffusion.log) |  |
| ar_token | ok | 2.4 | ar_token256q_mean | 119,808 | 19 | 35.8 | [log](logs/ar_token.log) |  |
| rnade | ok | 14.9 | a3_rnade | 46,819 | 819 | 3.7 | [log](logs/rnade.log) |  |
| gan | ok | 7.3 | a4_gan | 283,934 | 390 | 3.7 | [log](logs/gan.log) |  |
| sde_gan | ok | 14.3 | a5_sde_gan | 188,385 | 694 | 20.5 | [log](logs/sde_gan.log) |  |
| pure_diffusion | ok | 4.2 | a6_pure_diffusion | 3,913,758 | 19 | 35.7 | [log](logs/pure_diffusion.log) |  |
| kian_rnade | ok | 3.3 | a3k_kian_rnade | 7,621 | 75 |  | [log](logs/kian_rnade.log) |  |
| kian_rnade_s1 | ok | 3.6 | a3k_kian_rnade_s1 | 7,621 | 70 |  | [log](logs/kian_rnade_s1.log) |  |
| kian_rnade_s2 | ok | 3.5 | a3k_kian_rnade_s2 | 7,621 | 59 |  | [log](logs/kian_rnade_s2.log) |  |
| rnade_s1 | ok | 15.4 | a3_rnade_s1 | 46,819 | 827 | 4.9 | [log](logs/rnade_s1.log) |  |
| rnade_s2 | ok | 15.1 | a3_rnade_s2 | 46,819 | 829 | 3.1 | [log](logs/rnade_s2.log) |  |

## Leaderboard

| model | crps_mean | coverage90 | exceed_1pct | exceed_5pct | qlike | worst |payoff bias t| |
|---|---|---|---|---|---|---|
| baseline_bsm | 0.02412 | 0.8924 | 0.01794 | 0.04036 | -5.404 | 4.0 |
| baseline_garch | 0.02416 | 0.9283 | 0 | 0.01794 | -5.239 | 6.0 |
| ar_token256q_mean | 0.02481 | 0.9641 | 0 | 0.004484 | -5.059 | 9.0 |
| a6_pure_diffusion | 0.02489 | 0.8834 | 0.01345 | 0.07623 | -5.309 | 5.9 |
| a3_rnade_s2 | 0.02505 | 0.9058 | 0 | 0.04933 | -5.179 | 9.1 |
| ar_diffusion | 0.02507 | 0.9193 | 0.004484 | 0.04036 | -4.987 | 6.7 |
| a3k_kian_rnade_s1 | 0.02511 | 0.9013 | 0 | 0.004484 | -5.152 | 10.6 |
| a3k_kian_rnade_s2 | 0.02516 | 0.9058 | 0 | 0.004484 | -5.138 | 10.8 |
| a3k_kian_rnade | 0.0254 | 0.8834 | 0 | 0.01345 | -5.188 | 9.6 |
| a3_rnade | 0.02555 | 0.8924 | 0 | 0.04484 | -5.135 | 11.2 |
| a3_rnade_s1 | 0.02562 | 0.8879 | 0 | 0.04484 | -5.206 | 8.4 |
| a5_sde_gan | 0.03627 | 0.2915 | 0.4395 | 0.4843 | 30.24 | 2.8 |
| a4_gan | 0.04325 | 0.1525 | 0.5291 | 0.565 | 61.62 | 3.3 |
| baseline_bootstrap | 0.04489 | 0.6457 | 0.1166 | 0.2152 | -5.392 | 5.7 |

## Comparison

**backtest_pit**

![backtest_pit.png](figs/backtest_pit.png)

**backtest_summary**

![backtest_summary.png](figs/backtest_summary.png)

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

