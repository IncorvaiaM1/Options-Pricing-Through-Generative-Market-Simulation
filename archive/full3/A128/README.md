# A128, run `full3`

Started 2026-11-28T18:51:07, data `bench_data/A128` (synthetic). Collected 2026-11-29T17:39:36. Only files written after the start are included.

> **Warning:** fatnarwhal_quant not importable: hedging columns will be empty (pip install -e <fatnarwhal-quant>)

## Models

| model | status | min | label | params | train s | gen s | log | last error |
|---|---|---|---|---|---|---|---|---|
| ar_diffusion | ok | 10.8 | ar_diffusion | 2,088,321 | 290 | 319.1 | [log](logs/ar_diffusion.log) |  |
| ar_token | ok | 5.0 | ar_token256q_mean | 837,504 | 104 | 172.3 | [log](logs/ar_token.log) |  |
| ar_diffusion_s1 | ok | 10.8 | ar_diffusion_s1 | 2,088,321 | 289 | 318.8 | [log](logs/ar_diffusion_s1.log) |  |
| ar_diffusion_s2 | ok | 10.8 | ar_diffusion_s2 | 2,088,321 | 287 | 318.9 | [log](logs/ar_diffusion_s2.log) |  |
| ar_token_s1 | ok | 5.0 | ar_token256q_mean_s1 | 837,504 | 104 | 172.2 | [log](logs/ar_token_s1.log) |  |
| ar_token_s2 | ok | 5.0 | ar_token256q_mean_s2 | 837,504 | 103 | 172.1 | [log](logs/ar_token_s2.log) |  |

## Leaderboard

(common cells: 754 of 768 wing cells, 6 models with <= 25% empty wing cells)

| model | iv_err_atm | iv_err_wings | iv_err_wings_stressed | iv_nan_frac_wings | iv_err_wings_common | iv_err_wings_stressed_common | hedge_std_ratio_wings | hedge_abs_mean_minus_oracle_bps_wings | asian_rel_err | acf_abs_lag1_model | explosive_rate | gen_seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ar_diffusion_s1 | 0.365 | 0.862 | 0.944 | 0.00651 | 0.829 | 0.944 |  |  | 0.0283 | 0.111 | 2.62e-07 | 319 |
| ar_token256q_mean_s2 | 0.483 | 0.943 | 1.44 | 0.00391 | 0.927 | 1.44 |  |  | 0.0199 | 0.123 | 0 | 172 |
| ar_diffusion_s2 | 0.376 | 0.996 | 1.23 | 0.00651 | 0.968 | 1.23 |  |  | 0.0224 | 0.11 | 2.62e-07 | 319 |
| ar_token256q_mean | 0.433 | 0.999 | 1.53 | 0.0026 | 0.983 | 1.53 |  |  | 0.0175 | 0.117 | 0 | 172 |
| ar_token256q_mean_s1 | 0.47 | 1.07 | 1.75 | 0.00521 | 1.06 | 1.75 |  |  | 0.0167 | 0.114 | 0 | 172 |
| ar_diffusion | 0.482 | 1.26 | 1.63 | 0.00911 | 1.25 | 1.63 |  |  | 0.0195 | 0.108 | 9.54e-08 | 319 |

## Comparison

**smiles**

![smiles.png](figs/smiles.png)

**terminal_distributions**

![terminal_distributions.png](figs/terminal_distributions.png)

**trackA_leaderboard**

![trackA_leaderboard.png](figs/trackA_leaderboard.png)

## Training curves

**loss_all**

![loss_all.png](figs/loss_all.png)

**loss_ar_diffusion**

![loss_ar_diffusion.png](figs/loss_ar_diffusion.png)

**loss_ar_diffusion_s1**

![loss_ar_diffusion_s1.png](figs/loss_ar_diffusion_s1.png)

**loss_ar_diffusion_s2**

![loss_ar_diffusion_s2.png](figs/loss_ar_diffusion_s2.png)

**loss_ar_token**

![loss_ar_token.png](figs/loss_ar_token.png)

**loss_ar_token_s1**

![loss_ar_token_s1.png](figs/loss_ar_token_s1.png)

**loss_ar_token_s2**

![loss_ar_token_s2.png](figs/loss_ar_token_s2.png)

## Simulated paths

**paths_ar_diffusion**

![paths_ar_diffusion.png](figs/paths_ar_diffusion.png)

**paths_ar_diffusion_s1**

![paths_ar_diffusion_s1.png](figs/paths_ar_diffusion_s1.png)

**paths_ar_diffusion_s2**

![paths_ar_diffusion_s2.png](figs/paths_ar_diffusion_s2.png)

**paths_ar_token256q_mean**

![paths_ar_token256q_mean.png](figs/paths_ar_token256q_mean.png)

**paths_ar_token256q_mean_s1**

![paths_ar_token256q_mean_s1.png](figs/paths_ar_token256q_mean_s1.png)

**paths_ar_token256q_mean_s2**

![paths_ar_token256q_mean_s2.png](figs/paths_ar_token256q_mean_s2.png)

