Kian's evaluation: 150,053 SPY options (<= 20 trading days), price vs market

| model | R^2 all | MAE $ all | R^2 calls | MAE $ calls | R^2 puts | MAE $ puts |
|---|---|---|---|---|---|---|
| Kian's RNADE (his notebook), risk-neutral | 0.9983 | 0.89 | 0.9989 | 1.00 | 0.9883 | 0.80 |
| a3k_kian_rnade_s2, risk-neutral | 0.9983 | 0.90 | 0.9989 | 1.02 | 0.9888 | 0.80 |
| a3k_kian_rnade_s1, risk-neutral | 0.9983 | 0.90 | 0.9989 | 1.02 | 0.9879 | 0.80 |
| a3k_kian_rnade, risk-neutral | 0.9981 | 0.94 | 0.9988 | 1.07 | 0.9866 | 0.83 |
| a3_rnade_s2, risk-neutral | 0.9975 | 1.09 | 0.9986 | 1.20 | 0.9806 | 1.01 |
| a3_rnade, risk-neutral | 0.9976 | 1.09 | 0.9986 | 1.20 | 0.9817 | 1.00 |
| a6_pure_diffusion, risk-neutral | 0.9977 | 1.11 | 0.9986 | 1.22 | 0.9821 | 1.03 |
| a3_rnade_s1, risk-neutral | 0.9975 | 1.13 | 0.9985 | 1.25 | 0.9809 | 1.03 |
| ar_diffusion, risk-neutral | 0.9956 | 1.17 | 0.9967 | 1.38 | 0.9750 | 1.01 |
| baseline_garch, risk-neutral | 0.9972 | 1.25 | 0.9982 | 1.44 | 0.9801 | 1.10 |
| ar_token256q_mean, risk-neutral | 0.9970 | 1.34 | 0.9980 | 1.63 | 0.9797 | 1.10 |
| Black-Scholes at 20-day realized vol | 0.9963 | 1.44 | 0.9979 | 1.49 | 0.9708 | 1.40 |
| baseline_bsm, risk-neutral | 0.9962 | 1.47 | 0.9978 | 1.53 | 0.9697 | 1.43 |
| baseline_bootstrap, risk-neutral | 0.9960 | 1.51 | 0.9977 | 1.57 | 0.9683 | 1.46 |
| Kian's RNADE (his notebook), real-world | 0.9940 | 1.72 | 0.9953 | 2.35 | 0.9687 | 1.21 |
| a5_sde_gan, risk-neutral | 0.9870 | 2.75 | 0.9925 | 2.94 | 0.8971 | 2.60 |
| a4_gan, risk-neutral | 0.9865 | 2.80 | 0.9922 | 3.00 | 0.8932 | 2.65 |
| Intrinsic value only (no model) | 0.9859 | 2.83 | 0.9924 | 2.89 | 0.8812 | 2.77 |
| a7_path_flow_t, risk-neutral | -13.5500 | 31.03 | -7.5802 | 33.80 | -111.9962 | 28.79 |
