# Option pricing statistics, every model

## Data

- **Observations:** 119,355
- **Contracts:** 12,555
- **Observation dates:** 241
- **Period:** 2025-11-26 to 2026-11-11
- **Calls / puts:** 119,355 / 0
- **Trading days to expiry:** 10 to 30
- **Strikes:** 100 to 1100 (SPY 632 to 779)
- **Mean market price:** $26.82
- **Mean realized payoff (discounted):** $27.01
- **Expired worthless:** 51.0%
- **Pricing:** real-world (each model's raw simulated paths, no rescaling), discounted at r = 4%
- **Payoff:** what each option paid at expiry, discounted at r back to the observation date

## How to read the columns

- **Mean Prediction / Mean Target:** average price from the model (or market) and average of what it is compared against.
- **Bias:** mean (prediction - target). Positive = priced too high on average.
- **MAE / RMSE:** typical size of the error in dollars; RMSE weights large misses more.
- **Median / 95th percentile absolute error:** the typical row, and the worst 5% of rows.
- **R²:** share of the variation in the target the prices explain (1 = perfect, 0 = no better than the average). Against the market every sensible pricer scores above 0.98 because deep in-the-money options are mostly intrinsic value; against a single realized payoff even the market scores about 0.89.

## Model vs Market

| model | N | Mean Prediction | Mean Target | Bias | MAE | RMSE | Median Absolute Error | 95th Percentile Absolute Error | R² |
|---|---|---|---|---|---|---|---|---|---|
| Kian's RNADE (seed 0) | 119,355 | 29.6102 | 26.8198 | 2.7903 | 3.1422 | 4.4546 | 2.2880 | 9.3988 | 0.9913 |
| Kian's RNADE (seed 1) | 119,355 | 29.6278 | 26.8198 | 2.8080 | 3.1706 | 4.4420 | 2.3858 | 9.2368 | 0.9913 |
| Kian's RNADE (seed 2) | 119,355 | 29.9371 | 26.8198 | 3.1173 | 3.2838 | 4.4899 | 2.6071 | 9.1715 | 0.9911 |
| Kian's RNADE, original notebook run | 119,355 | 29.2774 | 26.8198 | 2.4576 | 2.8274 | 3.9911 | 2.0676 | 8.3137 | 0.9930 |
| Our RNADE (seed 0) | 119,355 | 30.0096 | 26.8198 | 3.1897 | 3.6667 | 5.3950 | 2.3570 | 11.5075 | 0.9872 |
| Our RNADE (seed 1) | 119,355 | 30.3928 | 26.8198 | 3.5730 | 3.9570 | 5.8388 | 2.5603 | 12.5328 | 0.9850 |
| Our RNADE (seed 2) | 119,355 | 30.2830 | 26.8198 | 3.4632 | 3.6419 | 5.3056 | 2.4556 | 11.2939 | 0.9876 |
| Pure diffusion | 119,355 | 32.3361 | 26.8198 | 5.5163 | 5.5180 | 6.9597 | 4.9067 | 13.3016 | 0.9787 |
| AR + diffusion | 119,355 | 33.3316 | 26.8198 | 6.5118 | 6.5197 | 10.4239 | 4.9661 | 16.5761 | 0.9522 |
| GARCH | 119,355 | 26.2525 | 26.8198 | -0.5673 | 1.8377 | 2.4954 | 1.3404 | 5.1720 | 0.9973 |
| AR + tokens | 119,355 | 31.3397 | 26.8198 | 4.5199 | 4.5689 | 5.4802 | 4.4732 | 9.7666 | 0.9868 |
| Black-Scholes at realized vol | 119,355 | 25.1406 | 26.8198 | -1.6792 | 2.2366 | 3.1745 | 1.6124 | 6.6938 | 0.9956 |
| Bootstrap | 119,355 | 33.8841 | 26.8198 | 7.0643 | 12.4158 | 22.3606 | 5.5205 | 48.9614 | 0.7801 |
| Neural SDE (GAN) | 119,355 | 29.3201 | 26.8198 | 2.5003 | 7.1656 | 11.4890 | 3.7408 | 24.1197 | 0.9419 |
| Conditional GAN | 119,355 | 31.7584 | 26.8198 | 4.9385 | 11.1324 | 18.8254 | 5.3088 | 41.9897 | 0.8441 |
| Black-Scholes at 20-day realized vol (closed form) | 119,355 | 25.7963 | 26.8198 | -1.0235 | 1.7267 | 2.5338 | 1.1545 | 5.3741 | 0.9972 |
| Intrinsic value only (no model) | 119,355 | 23.4357 | 26.8198 | -3.3842 | 3.6129 | 5.1838 | 2.3199 | 11.0050 | 0.9882 |

## vs Realized Payoff

| model | N | Mean Prediction | Mean Target | Bias | MAE | RMSE | Median Absolute Error | 95th Percentile Absolute Error | R² |
|---|---|---|---|---|---|---|---|---|---|
| Market price | 119,355 | 26.8198 | 27.0085 | -0.1886 | 9.9674 | 16.5698 | 5.1000 | 38.7753 | 0.8899 |
| Kian's RNADE (seed 0) | 119,355 | 29.6102 | 27.0085 | 2.6017 | 11.4940 | 17.7580 | 7.1791 | 40.8433 | 0.8735 |
| Kian's RNADE (seed 1) | 119,355 | 29.6278 | 27.0085 | 2.6193 | 11.4758 | 17.7087 | 7.2322 | 40.7086 | 0.8742 |
| Kian's RNADE (seed 2) | 119,355 | 29.9371 | 27.0085 | 2.9286 | 11.6069 | 17.7219 | 7.4393 | 39.9006 | 0.8740 |
| Kian's RNADE, original notebook run | 119,355 | 29.2774 | 27.0085 | 2.2690 | 11.2572 | 17.5110 | 6.9420 | 40.4120 | 0.8770 |
| Our RNADE (seed 0) | 119,355 | 30.0096 | 27.0085 | 3.0011 | 11.6638 | 17.9749 | 7.2389 | 40.7005 | 0.8704 |
| Our RNADE (seed 1) | 119,355 | 30.3928 | 27.0085 | 3.3843 | 11.8504 | 18.1616 | 7.5457 | 40.6537 | 0.8677 |
| Our RNADE (seed 2) | 119,355 | 30.2830 | 27.0085 | 3.2746 | 11.3841 | 17.3991 | 7.3103 | 38.5680 | 0.8786 |
| Pure diffusion | 119,355 | 32.3361 | 27.0085 | 5.3277 | 12.4321 | 18.0005 | 8.8485 | 38.6167 | 0.8701 |
| AR + diffusion | 119,355 | 33.3316 | 27.0085 | 6.3231 | 13.4152 | 19.6856 | 9.6013 | 41.2796 | 0.8446 |
| GARCH | 119,355 | 26.2525 | 27.0085 | -0.7559 | 10.1253 | 16.6666 | 5.1376 | 38.8067 | 0.8886 |
| AR + tokens | 119,355 | 31.3397 | 27.0085 | 4.3312 | 12.3781 | 17.8213 | 9.0122 | 38.5537 | 0.8726 |
| Black-Scholes at realized vol | 119,355 | 25.1406 | 27.0085 | -1.8679 | 9.6609 | 16.7355 | 4.3537 | 39.1188 | 0.8877 |
| Bootstrap | 119,355 | 33.8841 | 27.0085 | 6.8757 | 16.4896 | 26.3319 | 8.7620 | 59.3108 | 0.7219 |
| Neural SDE (GAN) | 119,355 | 29.3201 | 27.0085 | 2.3116 | 12.6232 | 20.9202 | 5.8339 | 46.4363 | 0.8245 |
| Conditional GAN | 119,355 | 31.7584 | 27.0085 | 4.7499 | 14.8166 | 24.1639 | 7.5850 | 54.8742 | 0.7658 |
| Black-Scholes at 20-day realized vol (closed form) | 119,355 | 25.7963 | 27.0085 | -1.2121 | 9.7614 | 16.7165 | 4.7082 | 39.1722 | 0.8879 |
| Intrinsic value only (no model) | 119,355 | 23.4357 | 27.0085 | -3.5728 | 9.2474 | 17.7359 | 1.7718 | 42.4170 | 0.8738 |
