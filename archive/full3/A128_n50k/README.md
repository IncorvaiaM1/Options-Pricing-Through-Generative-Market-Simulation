# A128_n50k, run `full3`

Started 2026-11-28T18:04:21, data `bench_data/A128_n50k` (synthetic). Collected 2026-11-29T16:51:14. Only files written after the start are included.

> **Warning:** n_train = 50000: AR+diffusion only beat the token head at 200k windows (results/v1); export with --n_train 200000 for the main table
> **Warning:** fatnarwhal_quant not importable: hedging columns will be empty (pip install -e <fatnarwhal-quant>)

## Models

| model | status | min | label | params | train s | gen s | log | last error |
|---|---|---|---|---|---|---|---|---|
| ar_diffusion | ok | 10.8 | ar_diffusion | 2,088,321 | 290 | 319.1 | [log](logs/ar_diffusion.log) |  |
| ar_token | ok | 5.0 | ar_token256q_mean | 837,504 | 105 | 172.3 | [log](logs/ar_token.log) |  |
| ar_diffusion_s1 | ok | 11.1 | ar_diffusion_s1 | 2,088,321 | 290 | 318.7 | [log](logs/ar_diffusion_s1.log) |  |
| ar_diffusion_s2 | ok | 10.8 | ar_diffusion_s2 | 2,088,321 | 287 | 319.2 | [log](logs/ar_diffusion_s2.log) |  |
| ar_token_s1 | ok | 5.0 | ar_token256q_mean_s1 | 837,504 | 104 | 172.2 | [log](logs/ar_token_s1.log) |  |
| ar_token_s2 | ok | 5.0 | ar_token256q_mean_s2 | 837,504 | 104 | 172.3 | [log](logs/ar_token_s2.log) |  |

## Leaderboard

(common cells: 733 of 768 wing cells, 6 models with <= 25% empty wing cells)

| model | iv_err_atm | iv_err_wings | iv_err_wings_stressed | iv_nan_frac_wings | iv_err_wings_common | iv_err_wings_stressed_common | hedge_std_ratio_wings | hedge_abs_mean_minus_oracle_bps_wings | asian_rel_err | acf_abs_lag1_model | explosive_rate | gen_seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ar_diffusion_s1 | 0.432 | 1.07 | 1.04 | 0.00521 | 0.997 | 1.04 |  |  | 0.0446 | 0.114 | 1.45e-06 | 319 |
| ar_token256q_mean_s1 | 0.636 | 1.27 | 1.97 | 0.00521 | 1.23 | 1.97 |  |  | 0.0285 | 0.106 | 0 | 172 |
| ar_token256q_mean_s2 | 0.749 | 1.38 | 2.24 | 0.00911 | 1.36 | 2.24 |  |  | 0.0416 | 0.111 | 0 | 172 |
| ar_token256q_mean | 0.758 | 1.38 | 2.24 | 0.0104 | 1.37 | 2.24 |  |  | 0.0337 | 0.108 | 0 | 172 |
| ar_diffusion_s2 | 0.708 | 1.54 | 1.87 | 0.0143 | 1.5 | 1.87 |  |  | 0.0354 | 0.113 | 1.48e-06 | 319 |
| ar_diffusion | 0.804 | 2.09 | 2.22 | 0.026 | 2.06 | 2.22 |  |  | 0.0457 | 0.101 | 1.05e-06 | 319 |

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

