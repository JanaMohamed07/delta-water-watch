# Experimental results (TerraClimate + Spark)

TerraClimate monthly pixels processed with Apache Spark 4.2.0: 566,100 rows,
3,145 pixels, 2010-01-01 to 2024-12-01. Raw input: 41.2 MB.
Target: next month's climatic water deficit (mm/month). Validation starts 2020-10-01;
test: 2022-11-01 to 2024-12-01.
Train/validation/test rows: 367,965 / 78,625 / 81,770.

```csv
model,MAE,MSE,RMSE
Persistence,26.192796869267458,967.7707286290818,31.109013623531713
Seasonal naive,6.076314051608165,65.32728775834663,8.082529787037387
Three-month mean,49.25383677795444,3100.268502697274,55.68005480149309
Gradient boosting,6.5611581950694156,73.17027944166728,8.55396279169294
```

Gradient boosting MAE change versus the best baseline (Seasonal naive): -7.98% reduction (negative means worse).
Selected on validation: level formulation, depth 4. Validation MAE of every candidate: [{'mode': 'level', 'depth': 4, 'MAE': 8.75547114173898}, {'mode': 'residual', 'depth': 4, 'MAE': 9.045731291466447}].
Consistency audit: max |def - (pet - aet)| = 0.1 mm.
TerraClimate is a modelled product (not field measurements) and its water balance has no irrigation term,
so for the irrigated Nile Delta these values describe climatic demand versus rainfall, not actual crop water use.
Stage timings (seconds): {'ingest_and_clean': 17.8, 'features_and_parquet': 4.9, 'train_and_evaluate': 78.8}.
