# Option pricing statistics, every model

## Data

- **Observations:** 150,053
- **Contracts:** 23,647
- **Observation dates:** 230
- **Period:** 2025-12-01 to 2026-10-29
- **Calls / puts:** 66,979 / 83,074
- **Trading days to expiry:** 10 to 20
- **Strikes:** 100 to 1050 (SPY 632 to 779)
- **Mean market price:** $15.47
- **Mean realized payoff (discounted):** $14.68
- **Expired worthless:** 67.4%
- **Pricing:** risk-neutral (paths rescaled to the forward, r = 4%, q = 1.2%)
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
| Kian's RNADE (seed 0) | 150,053 | 15.0745 | 15.4675 | -0.3929 | 0.9405 | 1.5336 | 0.4737 | 3.3841 | 0.9981 |
| Kian's RNADE (seed 1) | 150,053 | 15.1973 | 15.4675 | -0.2702 | 0.9005 | 1.4707 | 0.4590 | 3.2137 | 0.9983 |
| Kian's RNADE (seed 2) | 150,053 | 15.2661 | 15.4675 | -0.2013 | 0.8988 | 1.4378 | 0.4911 | 3.0287 | 0.9983 |
| Kian's RNADE, original notebook run | 150,053 | 15.1700 | 15.4675 | -0.2975 | 0.8885 | 1.4476 | 0.4584 | 3.0765 | 0.9983 |
| Our RNADE (seed 0) | 150,053 | 15.1353 | 15.4675 | -0.3322 | 1.0941 | 1.7297 | 0.5863 | 3.7652 | 0.9976 |
| Our RNADE (seed 1) | 150,053 | 15.2149 | 15.4675 | -0.2526 | 1.1298 | 1.7773 | 0.6009 | 3.8484 | 0.9975 |
| Our RNADE (seed 2) | 150,053 | 15.3696 | 15.4675 | -0.0978 | 1.0930 | 1.7609 | 0.5730 | 3.8865 | 0.9975 |
| Pure diffusion | 150,053 | 14.8741 | 15.4675 | -0.5934 | 1.1147 | 1.7098 | 0.6541 | 3.6936 | 0.9977 |
| AR + diffusion | 150,053 | 15.2603 | 15.4675 | -0.2072 | 1.1746 | 2.3435 | 0.5989 | 4.0236 | 0.9956 |
| GARCH | 150,053 | 15.0142 | 15.4675 | -0.4532 | 1.2511 | 1.8634 | 0.7922 | 4.0909 | 0.9972 |
| AR + tokens | 150,053 | 15.9631 | 15.4675 | 0.4956 | 1.3378 | 1.9436 | 0.8280 | 4.1197 | 0.9970 |
| Black-Scholes at realized vol | 150,053 | 14.5367 | 15.4675 | -0.9308 | 1.4744 | 2.1774 | 0.9378 | 4.6137 | 0.9962 |
| Bootstrap | 150,053 | 14.4366 | 15.4675 | -1.0308 | 1.5103 | 2.2268 | 0.9662 | 4.6903 | 0.9960 |
| Neural SDE (GAN) | 150,053 | 12.8770 | 15.4675 | -2.5905 | 2.7523 | 4.0348 | 1.6100 | 8.6790 | 0.9870 |
| Conditional GAN | 150,053 | 12.7782 | 15.4675 | -2.6892 | 2.8044 | 4.1160 | 1.6218 | 8.8533 | 0.9865 |
| Black-Scholes at 20-day realized vol (closed form) | 150,053 | 14.4972 | 15.4675 | -0.9702 | 1.4396 | 2.1434 | 0.9086 | 4.5985 | 0.9963 |
| Intrinsic value only (no model) | 150,053 | 12.7822 | 15.4675 | -2.6853 | 2.8275 | 4.2012 | 1.5815 | 9.1846 | 0.9859 |

## vs Realized Payoff

| model | N | Mean Prediction | Mean Target | Bias | MAE | RMSE | Median Absolute Error | 95th Percentile Absolute Error | R² |
|---|---|---|---|---|---|---|---|---|---|
| Market price | 150,053 | 15.4675 | 14.6785 | 0.7890 | 6.3831 | 11.8291 | 2.2900 | 27.0105 | 0.8986 |
| Kian's RNADE (seed 0) | 150,053 | 15.0745 | 14.6785 | 0.3961 | 6.3073 | 12.0173 | 2.1106 | 27.6764 | 0.8954 |
| Kian's RNADE (seed 1) | 150,053 | 15.1973 | 14.6785 | 0.5188 | 6.3687 | 12.0204 | 2.2296 | 27.5728 | 0.8953 |
| Kian's RNADE (seed 2) | 150,053 | 15.2661 | 14.6785 | 0.5876 | 6.3908 | 12.0163 | 2.2597 | 27.6596 | 0.8954 |
| Kian's RNADE, original notebook run | 150,053 | 15.1700 | 14.6785 | 0.4915 | 6.3466 | 12.0081 | 2.1836 | 27.6676 | 0.8955 |
| Our RNADE (seed 0) | 150,053 | 15.1353 | 14.6785 | 0.4568 | 6.3063 | 11.9192 | 2.1255 | 27.2054 | 0.8971 |
| Our RNADE (seed 1) | 150,053 | 15.2149 | 14.6785 | 0.5364 | 6.3534 | 11.9651 | 2.1648 | 27.2493 | 0.8963 |
| Our RNADE (seed 2) | 150,053 | 15.3696 | 14.6785 | 0.6911 | 6.4411 | 11.9473 | 2.3229 | 27.1540 | 0.8966 |
| Pure diffusion | 150,053 | 14.8741 | 14.6785 | 0.1956 | 6.1520 | 11.9085 | 1.7321 | 27.3670 | 0.8972 |
| AR + diffusion | 150,053 | 15.2603 | 14.6785 | 0.5818 | 6.3624 | 12.0358 | 2.0349 | 27.7180 | 0.8950 |
| GARCH | 150,053 | 15.0142 | 14.6785 | 0.3357 | 6.2165 | 11.9141 | 1.9272 | 27.4327 | 0.8971 |
| AR + tokens | 150,053 | 15.9631 | 14.6785 | 1.2846 | 6.7920 | 12.1525 | 2.8982 | 27.1247 | 0.8930 |
| Black-Scholes at realized vol | 150,053 | 14.5367 | 14.6785 | -0.1418 | 5.9444 | 11.9020 | 1.2744 | 27.5144 | 0.8974 |
| Bootstrap | 150,053 | 14.4366 | 14.6785 | -0.2419 | 5.9121 | 11.9241 | 1.1691 | 27.7499 | 0.8970 |
| Neural SDE (GAN) | 150,053 | 12.8770 | 14.6785 | -1.8015 | 5.3873 | 12.3168 | 0.0000 | 29.1235 | 0.8901 |
| Conditional GAN | 150,053 | 12.7782 | 14.6785 | -1.9003 | 5.3468 | 12.3321 | 0.0000 | 29.3081 | 0.8898 |
| Black-Scholes at 20-day realized vol (closed form) | 150,053 | 14.4972 | 14.6785 | -0.1813 | 5.9200 | 11.9061 | 1.2523 | 27.5210 | 0.8973 |
| Intrinsic value only (no model) | 150,053 | 12.7822 | 14.6785 | -1.8963 | 5.3595 | 12.3510 | 0.0000 | 29.4155 | 0.8895 |
