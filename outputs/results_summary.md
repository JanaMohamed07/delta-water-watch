# Experimental results

Real NASA POWER data: 76,704 daily rows across 6 representative points,
1991-01-01 to 2025-12-31.
Validation starts 2015-07-04; test: 2020-10-02 to 2025-12-31.
Train/validation/test rows: 53,658 / 11,502 / 11,502.

```csv
model,MAE,MSE,RMSE
Persistence,0.35977483359949286,0.28701936449003235,0.5357418823370377
Seven-day mean,0.4418471887593587,0.36059177223787686,0.6004929410391739
Gradient boosting,0.31599902014284287,0.20128899008997214,0.44865241567384
```

Gradient boosting MAE reduction versus persistence: 12.17% (negative means worse).
These scores evaluate next-day forecasts of a weather-derived ET0 estimate, not actual crop stress.
The target is Hargreaves-Samani ET0 calculated from next-day temperature. Next-day weather is never an input.
Held-out dates are common across all sites. Earlier test observations are allowed as inputs for later one-day forecasts.
The final snapshot is historical, not a live weather service.
