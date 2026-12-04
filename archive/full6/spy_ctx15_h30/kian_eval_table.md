Kian's evaluation: 119,355 SPY options, price vs market

| model | R^2 all | MAE $ all | R^2 calls | MAE $ calls | R^2 puts | MAE $ puts |
|---|---|---|---|---|---|---|
| Market price itself | 1.0000 | 0.00 | 1.0000 | 0.00 | -- | -- |
| a3k_kian_rnade_s2, risk-neutral | 0.9988 | 1.07 | 0.9988 | 1.07 | -- | -- |
| a3k_kian_rnade_s1, risk-neutral | 0.9987 | 1.11 | 0.9987 | 1.11 | -- | -- |
| a3k_kian_rnade, risk-neutral | 0.9986 | 1.19 | 0.9986 | 1.19 | -- | -- |
| a3_rnade, risk-neutral | 0.9982 | 1.35 | 0.9982 | 1.35 | -- | -- |
| a3_rnade_s1, risk-neutral | 0.9980 | 1.44 | 0.9980 | 1.44 | -- | -- |
| a6_pure_diffusion, risk-neutral | 0.9981 | 1.46 | 0.9981 | 1.46 | -- | -- |
| a3_rnade_s2, risk-neutral | 0.9979 | 1.47 | 0.9979 | 1.47 | -- | -- |
| baseline_garch, risk-neutral | 0.9978 | 1.62 | 0.9978 | 1.62 | -- | -- |
| Black-Scholes at 20-day realized vol | 0.9972 | 1.73 | 0.9972 | 1.73 | -- | -- |
| baseline_bsm, risk-neutral | 0.9971 | 1.79 | 0.9971 | 1.79 | -- | -- |
| baseline_garch, real-world | 0.9973 | 1.84 | 0.9973 | 1.84 | -- | -- |
| baseline_bootstrap, risk-neutral | 0.9969 | 1.84 | 0.9969 | 1.84 | -- | -- |
| ar_token256q_mean, risk-neutral | 0.9974 | 1.87 | 0.9974 | 1.87 | -- | -- |
| ar_diffusion, risk-neutral | 0.9901 | 1.91 | 0.9901 | 1.91 | -- | -- |
| baseline_bsm, real-world | 0.9956 | 2.24 | 0.9956 | 2.24 | -- | -- |
| Kian's RNADE (his notebook), real-world | 0.9930 | 2.83 | 0.9930 | 2.83 | -- | -- |
| a3k_kian_rnade, real-world | 0.9913 | 3.14 | 0.9913 | 3.14 | -- | -- |
| a3k_kian_rnade_s1, real-world | 0.9913 | 3.17 | 0.9913 | 3.17 | -- | -- |
| a3k_kian_rnade_s2, real-world | 0.9911 | 3.28 | 0.9911 | 3.28 | -- | -- |
| Intrinsic value only (no model) | 0.9882 | 3.61 | 0.9882 | 3.61 | -- | -- |
| a3_rnade_s2, real-world | 0.9876 | 3.64 | 0.9876 | 3.64 | -- | -- |
| a3_rnade, real-world | 0.9872 | 3.67 | 0.9872 | 3.67 | -- | -- |
| a5_sde_gan, risk-neutral | 0.9881 | 3.69 | 0.9881 | 3.69 | -- | -- |
| a4_gan, risk-neutral | 0.9875 | 3.79 | 0.9875 | 3.79 | -- | -- |
| a3_rnade_s1, real-world | 0.9850 | 3.96 | 0.9850 | 3.96 | -- | -- |
| ar_token256q_mean, real-world | 0.9868 | 4.57 | 0.9868 | 4.57 | -- | -- |
| a6_pure_diffusion, real-world | 0.9787 | 5.52 | 0.9787 | 5.52 | -- | -- |
| ar_diffusion, real-world | 0.9522 | 6.52 | 0.9522 | 6.52 | -- | -- |
| a5_sde_gan, real-world | 0.9419 | 7.17 | 0.9419 | 7.17 | -- | -- |
| a4_gan, real-world | 0.8441 | 11.13 | 0.8441 | 11.13 | -- | -- |
| baseline_bootstrap, real-world | 0.7801 | 12.42 | 0.7801 | 12.42 | -- | -- |

Same options, price vs what each option actually paid at expiry (discounted at r)

| model | R^2 | MAE $ | MAE $ calls | MAE $ puts | mean (price - payoff) $ | closer to payoff than market |
|---|---|---|---|---|---|---|
| a4_gan, risk-neutral | 0.8735 | 9.23 | 9.23 | -- | -3.81 | 71.7% |
| Intrinsic value only (no model) | 0.8738 | 9.25 | 9.25 | -- | -3.57 | 71.5% |
| a5_sde_gan, risk-neutral | 0.8739 | 9.26 | 9.26 | -- | -3.71 | 71.7% |
| baseline_bsm, real-world | 0.8877 | 9.66 | 9.66 | -- | -1.87 | 61.0% |
| a3_rnade_s1, risk-neutral | 0.8886 | 9.72 | 9.72 | -- | -0.85 | 62.8% |
| Black-Scholes at 20-day realized vol | 0.8879 | 9.76 | 9.76 | -- | -1.21 | 59.1% |
| a3_rnade, risk-neutral | 0.8901 | 9.78 | 9.78 | -- | -0.54 | 61.1% |
| baseline_bsm, risk-neutral | 0.8886 | 9.78 | 9.78 | -- | -1.18 | 59.1% |
| baseline_bootstrap, risk-neutral | 0.8873 | 9.79 | 9.79 | -- | -1.33 | 60.1% |
| a3_rnade_s2, risk-neutral | 0.8877 | 9.86 | 9.86 | -- | -0.67 | 60.8% |
| Market price itself | 0.8899 | 9.97 | 9.97 | -- | -0.19 | 0.0% |
| a3k_kian_rnade, risk-neutral | 0.8841 | 10.00 | 10.00 | -- | -0.77 | 61.3% |
| a6_pure_diffusion, risk-neutral | 0.8869 | 10.01 | 10.01 | -- | -0.82 | 40.7% |
| a3k_kian_rnade_s1, risk-neutral | 0.8838 | 10.10 | 10.10 | -- | -0.59 | 57.2% |
| baseline_garch, real-world | 0.8886 | 10.13 | 10.13 | -- | -0.76 | 39.3% |
| a3k_kian_rnade_s2, risk-neutral | 0.8839 | 10.20 | 10.20 | -- | -0.43 | 50.0% |
| baseline_garch, risk-neutral | 0.8878 | 10.26 | 10.26 | -- | -0.38 | 37.2% |
| ar_diffusion, risk-neutral | 0.8776 | 10.68 | 10.68 | -- | +0.12 | 45.6% |
| ar_token256q_mean, risk-neutral | 0.8813 | 11.04 | 11.04 | -- | +0.85 | 28.7% |
| Kian's RNADE (his notebook), real-world | 0.8770 | 11.26 | 11.26 | -- | +2.27 | 37.9% |
| a3_rnade_s2, real-world | 0.8786 | 11.38 | 11.38 | -- | +3.27 | 37.7% |
| a3k_kian_rnade_s1, real-world | 0.8742 | 11.48 | 11.48 | -- | +2.62 | 36.1% |
| a3k_kian_rnade, real-world | 0.8735 | 11.49 | 11.49 | -- | +2.60 | 36.4% |
| a3k_kian_rnade_s2, real-world | 0.8740 | 11.61 | 11.61 | -- | +2.93 | 33.3% |
| a3_rnade, real-world | 0.8704 | 11.66 | 11.66 | -- | +3.00 | 35.4% |
| a3_rnade_s1, real-world | 0.8677 | 11.85 | 11.85 | -- | +3.38 | 34.2% |
| ar_token256q_mean, real-world | 0.8726 | 12.38 | 12.38 | -- | +4.33 | 25.6% |
| a6_pure_diffusion, real-world | 0.8701 | 12.43 | 12.43 | -- | +5.33 | 21.3% |
| a5_sde_gan, real-world | 0.8245 | 12.62 | 12.62 | -- | +2.31 | 56.2% |
| ar_diffusion, real-world | 0.8446 | 13.42 | 13.42 | -- | +6.32 | 23.7% |
| a4_gan, real-world | 0.7658 | 14.82 | 14.82 | -- | +4.75 | 52.3% |
| baseline_bootstrap, real-world | 0.7219 | 16.49 | 16.49 | -- | +6.88 | 40.5% |
