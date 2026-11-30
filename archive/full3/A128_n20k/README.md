# A128_n20k, run `full3`

Started 2026-11-28T17:18:09, data `bench_data/A128_n20k` (synthetic). Collected 2026-11-29T16:02:46. Only files written after the start are included.

> **Warning:** n_train = 20000: AR+diffusion only beat the token head at 200k windows (results/v1); export with --n_train 200000 for the main table
> **Warning:** fatnarwhal_quant not importable: hedging columns will be empty (pip install -e <fatnarwhal-quant>)

## Models

| model | status | min | label | params | train s | gen s | log | last error |
|---|---|---|---|---|---|---|---|---|
| ar_diffusion | ok | 10.9 | ar_diffusion | 2,088,321 | 290 | 319.0 | [log](logs/ar_diffusion.log) |  |
| ar_token | ok | 5.7 | ar_token256q_mean | 837,504 | 103 | 172.0 | [log](logs/ar_token.log) |  |
| ar_diffusion_s1 | ok | 11.2 | ar_diffusion_s1 | 2,088,321 | 301 | 318.9 | [log](logs/ar_diffusion_s1.log) |  |
| ar_diffusion_s2 | ok | 10.8 | ar_diffusion_s2 | 2,088,321 | 291 | 319.1 | [log](logs/ar_diffusion_s2.log) |  |
| ar_token_s1 | ok | 5.2 | ar_token256q_mean_s1 | 837,504 | 110 | 172.3 | [log](logs/ar_token_s1.log) |  |
| ar_token_s2 | ok | 5.0 | ar_token256q_mean_s2 | 837,504 | 105 | 172.3 | [log](logs/ar_token_s2.log) |  |

## Leaderboard

(common cells: 724 of 768 wing cells, 6 models with <= 25% empty wing cells)

| model | iv_err_atm | iv_err_wings | iv_err_wings_stressed | iv_nan_frac_wings | iv_err_wings_common | iv_err_wings_stressed_common | hedge_std_ratio_wings | hedge_abs_mean_minus_oracle_bps_wings | asian_rel_err | acf_abs_lag1_model | explosive_rate | gen_seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ar_token256q_mean_s2 | 1 | 1.41 | 2.1 | 0.013 | 1.38 | 2.1 |  |  | 0.0498 | 0.111 | 0 | 172 |
| ar_token256q_mean_s1 | 1.01 | 1.7 | 2.63 | 0.0169 | 1.68 | 2.62 |  |  | 0.0507 | 0.109 | 0 | 172 |
| ar_diffusion | 0.912 | 1.81 | 2.41 | 0.0117 | 1.76 | 2.41 |  |  | 0.0457 | 0.113 | 4.32e-06 | 319 |
| ar_diffusion_s2 | 0.823 | 1.86 | 2.71 | 0.0234 | 1.85 | 2.72 |  |  | 0.0366 | 0.0926 | 3.03e-06 | 319 |
| ar_token256q_mean | 1.1 | 1.95 | 3.1 | 0.0195 | 1.94 | 3.09 |  |  | 0.058 | 0.0955 | 0 | 172 |
| ar_diffusion_s1 | 3.96 | 3.98 | 8.4 | 0.0026 | 4.05 | 8.43 |  |  | 0.148 | 0.115 | 9.35e-06 | 319 |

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

