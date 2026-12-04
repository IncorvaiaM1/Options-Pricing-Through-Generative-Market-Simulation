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
| Kian's RNADE (seed 0) | 119,355 | 26.2379 | 26.8198 | -0.5819 | 1.1944 | 1.8095 | 0.7518 | 3.9340 | 0.9986 |
| Kian's RNADE (seed 1) | 119,355 | 26.4190 | 26.8198 | -0.4009 | 1.1136 | 1.7243 | 0.6528 | 3.7579 | 0.9987 |
| Kian's RNADE (seed 2) | 119,355 | 26.5818 | 26.8198 | -0.2381 | 1.0740 | 1.6855 | 0.6046 | 3.6573 | 0.9988 |
| Our RNADE (seed 0) | 119,355 | 26.4668 | 26.8198 | -0.3531 | 1.3510 | 2.0356 | 0.8599 | 4.3211 | 0.9982 |
| Our RNADE (seed 1) | 119,355 | 26.1620 | 26.8198 | -0.6579 | 1.4369 | 2.1290 | 0.9371 | 4.5865 | 0.9980 |
| Our RNADE (seed 2) | 119,355 | 26.3369 | 26.8198 | -0.4829 | 1.4704 | 2.1787 | 0.9630 | 4.6156 | 0.9979 |
| Pure diffusion | 119,355 | 26.1835 | 26.8198 | -0.6363 | 1.4554 | 2.0972 | 0.9371 | 4.4523 | 0.9981 |
| AR + diffusion | 119,355 | 27.1262 | 26.8198 | 0.3064 | 1.9125 | 4.7387 | 0.9066 | 5.9084 | 0.9901 |
| GARCH | 119,355 | 26.6307 | 26.8198 | -0.1892 | 1.6225 | 2.2348 | 1.1684 | 4.7012 | 0.9978 |
| AR + tokens | 119,355 | 27.8571 | 26.8198 | 1.0372 | 1.8668 | 2.4411 | 1.5427 | 4.7812 | 0.9974 |
| Black-Scholes at realized vol | 119,355 | 25.8330 | 26.8198 | -0.9868 | 1.7868 | 2.5827 | 1.2440 | 5.4818 | 0.9971 |
| Bootstrap | 119,355 | 25.6779 | 26.8198 | -1.1419 | 1.8393 | 2.6605 | 1.2712 | 5.6322 | 0.9969 |
| Neural SDE (GAN) | 119,355 | 23.2975 | 26.8198 | -3.5223 | 3.6869 | 5.1910 | 2.5283 | 10.7289 | 0.9881 |
| Conditional GAN | 119,355 | 23.1951 | 26.8198 | -3.6247 | 3.7859 | 5.3406 | 2.5700 | 11.1139 | 0.9875 |
| Black-Scholes at 20-day realized vol (closed form) | 119,355 | 25.7963 | 26.8198 | -1.0235 | 1.7267 | 2.5338 | 1.1545 | 5.3741 | 0.9972 |
| Intrinsic value only (no model) | 119,355 | 23.4357 | 26.8198 | -3.3842 | 3.6129 | 5.1838 | 2.3199 | 11.0050 | 0.9882 |

## vs Realized Payoff

| model | N | Mean Prediction | Mean Target | Bias | MAE | RMSE | Median Absolute Error | 95th Percentile Absolute Error | R² |
|---|---|---|---|---|---|---|---|---|---|
| Market price | 119,355 | 26.8198 | 27.0085 | -0.1886 | 9.9674 | 16.5698 | 5.1000 | 38.7753 | 0.8899 |
| Kian's RNADE (seed 0) | 119,355 | 26.2379 | 27.0085 | -0.7706 | 10.0036 | 16.9999 | 4.8711 | 40.0944 | 0.8841 |
| Kian's RNADE (seed 1) | 119,355 | 26.4190 | 27.0085 | -0.5895 | 10.1003 | 17.0232 | 5.0366 | 40.1425 | 0.8838 |
| Kian's RNADE (seed 2) | 119,355 | 26.5818 | 27.0085 | -0.4267 | 10.1972 | 17.0121 | 5.2165 | 40.0185 | 0.8839 |
| Our RNADE (seed 0) | 119,355 | 26.4668 | 27.0085 | -0.5417 | 9.7828 | 16.5519 | 4.7632 | 38.8856 | 0.8901 |
| Our RNADE (seed 1) | 119,355 | 26.1620 | 27.0085 | -0.8465 | 9.7201 | 16.6665 | 4.5752 | 39.0427 | 0.8886 |
| Our RNADE (seed 2) | 119,355 | 26.3369 | 27.0085 | -0.6716 | 9.8566 | 16.7313 | 4.7360 | 39.0440 | 0.8877 |
| Pure diffusion | 119,355 | 26.1835 | 27.0085 | -0.8250 | 10.0103 | 16.7943 | 4.8707 | 39.4195 | 0.8869 |
| AR + diffusion | 119,355 | 27.1262 | 27.0085 | 0.1177 | 10.6763 | 17.4675 | 5.5629 | 40.7285 | 0.8776 |
| GARCH | 119,355 | 26.6307 | 27.0085 | -0.3778 | 10.2558 | 16.7288 | 5.3787 | 38.8649 | 0.8878 |
| AR + tokens | 119,355 | 27.8571 | 27.0085 | 0.8486 | 11.0364 | 17.2042 | 6.7025 | 39.0833 | 0.8813 |
| Black-Scholes at realized vol | 119,355 | 25.8330 | 27.0085 | -1.1755 | 9.7834 | 16.6679 | 4.7419 | 38.9013 | 0.8886 |
| Bootstrap | 119,355 | 25.6779 | 27.0085 | -1.3306 | 9.7860 | 16.7638 | 4.6436 | 39.2694 | 0.8873 |
| Neural SDE (GAN) | 119,355 | 23.2975 | 27.0085 | -3.7110 | 9.2642 | 17.7323 | 2.0251 | 42.7224 | 0.8739 |
| Conditional GAN | 119,355 | 23.1951 | 27.0085 | -3.8133 | 9.2291 | 17.7613 | 1.7853 | 42.9105 | 0.8735 |
| Black-Scholes at 20-day realized vol (closed form) | 119,355 | 25.7963 | 27.0085 | -1.2121 | 9.7614 | 16.7165 | 4.7082 | 39.1722 | 0.8879 |
| Intrinsic value only (no model) | 119,355 | 23.4357 | 27.0085 | -3.5728 | 9.2474 | 17.7359 | 1.7718 | 42.4170 | 0.8738 |
