"""Download NASA weather, estimate demand, and evaluate next-day forecasts."""
import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
API = "https://power.larc.nasa.gov/api/temporal/daily/point"
PARAMETERS = ["T2M", "T2M_MAX", "T2M_MIN", "PRECTOTCORR", "RH2M", "WS2M"]
# Regularly spaced representative points, not farms or administrative boundaries.
SITES = {f"{row} Delta {col}": (lat, lon)
         for row, lat in [("South", 30.5), ("Central", 31.0), ("North", 31.5)]
         for col, lon in [("West", 30.5), ("East", 31.5)]}
FEATURES = PARAMETERS + ["lat", "lon", "sin_doy", "cos_doy", "et0_mm",
                         "et0_lag1", "et0_mean7", "rain_sum7"]


def download(start, end):
    import requests
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    start_date, end_date = pd.to_datetime(start, format="%Y%m%d"), pd.to_datetime(end, format="%Y%m%d")
    if end_date <= start_date:
        raise ValueError("End date must follow start date.")
    cache = DATA / "raw"
    cache.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=Retry(
        total=4, backoff_factor=2, status_forcelist=[429, 500, 502, 503, 504])))
    frames, sources = [], []
    for site, (lat, lon) in SITES.items():
        path = cache / f"{site.replace(' ', '_')}_{start}_{end}.json"
        if path.exists():
            payload = json.loads(path.read_text())
        else:
            print(f"Downloading {site}...", flush=True)
            response = session.get(API, params={"parameters": ",".join(PARAMETERS),
                "community": "AG", "latitude": lat, "longitude": lon,
                "start": start, "end": end, "format": "JSON", "time-standard": "LST"}, timeout=180)
            response.raise_for_status()
            payload = response.json()
            if not set(PARAMETERS).issubset(payload.get("properties", {}).get("parameter", {})):
                raise ValueError(f"Incomplete NASA response for {site}")
            path.write_text(json.dumps(payload))
        frame = pd.DataFrame(payload["properties"]["parameter"])
        frame.index = pd.to_datetime(frame.index, format="%Y%m%d")
        frame.index.name = "date"
        frame = frame.reset_index().assign(site=site, lat=lat, lon=lon)
        frames.append(frame)
        sources.append({"site": site, "lat": lat, "lon": lon,
                        "raw_file": str(path.relative_to(ROOT)),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                        "header": payload.get("header"), "parameters": payload.get("parameters")})
    raw = pd.concat(frames, ignore_index=True)
    raw.to_csv(DATA / "weather_raw.csv", index=False)
    (DATA / "provenance.json").write_text(json.dumps({
        "source": API, "start": start, "end": end, "time_standard": "LST",
        "assembled_at_utc": datetime.now(timezone.utc).isoformat(), "sites": sources}, indent=2))
    return raw


def clean(raw):
    required = {"date", "site", "lat", "lon", *PARAMETERS}
    if not required.issubset(raw.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(raw.columns))}")
    df = raw.copy()
    df["date"] = pd.to_datetime(df.date, errors="coerce")
    df["site"] = df.site.astype("string").str.strip()
    invalid_keys = df.date.isna() | df.site.isna() | df.site.eq("")
    report = {"input_rows": len(df), "invalid_key_rows": int(invalid_keys.sum())}
    df = df.loc[~invalid_keys].copy()
    report["duplicate_rows"] = int(df.duplicated(["site", "date"]).sum())
    df = df.drop_duplicates(["site", "date"]).sort_values(["site", "date"])
    for col in PARAMETERS + ["lat", "lon"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").replace(-999, np.nan)
    limits = {"T2M": (-60, 60), "T2M_MIN": (-60, 60), "T2M_MAX": (-60, 60),
              "PRECTOTCORR": (0, 1000), "RH2M": (0, 100), "WS2M": (0, 100),
              "lat": (-90, 90), "lon": (-180, 180)}
    report["invalid_values"] = {}
    for col, (lo, hi) in limits.items():
        bad = df[col].notna() & ~df[col].between(lo, hi)
        report["invalid_values"][col] = int(bad.sum())
        df.loc[bad, col] = np.nan
    bad_temp = (df.T2M_MIN > df.T2M_MAX) | (df.T2M < df.T2M_MIN) | (df.T2M > df.T2M_MAX)
    report["inconsistent_temperature_rows"] = int(bad_temp.sum())
    df.loc[bad_temp, ["T2M", "T2M_MIN", "T2M_MAX"]] = np.nan
    report["missing_before_fill"] = {k: int(v) for k, v in df[PARAMETERS].isna().sum().items()}
    # Missing dates stay explicit: shifting must always mean one calendar day.
    parts = []
    for site, group in df.groupby("site"):
        coords = group[["lat", "lon"]].dropna().drop_duplicates()
        if len(coords) != 1:
            raise ValueError(f"Expected one valid coordinate pair for {site}")
        group = group.set_index("date").reindex(pd.date_range(group.date.min(), group.date.max(), name="date"))
        group["site"] = site
        group[["lat", "lon"]] = coords.iloc[0].to_numpy()
        group["observed_temperature"] = group[["T2M_MIN", "T2M_MAX"]].notna().all(axis=1)
        # Causal fill: never interpolate using tomorrow's weather.
        group[PARAMETERS] = group[PARAMETERS].ffill(limit=3)
        parts.append(group.reset_index())
    result = pd.concat(parts, ignore_index=True)
    report["calendar_rows_inserted"] = len(result) - len(df)
    report["output_rows"] = len(result)
    report["missing_after_fill"] = {k: int(v) for k, v in result[PARAMETERS].isna().sum().items()}
    return result, report


def estimate_et0(df):
    """Hargreaves-Samani; extraterrestrial radiation in MJ/m²/day -> mm/day."""
    day = df.date.dt.dayofyear.to_numpy()
    phi = np.radians(df.lat.to_numpy())
    dr = 1 + 0.033 * np.cos(2 * np.pi * day / 365)
    delta = 0.409 * np.sin(2 * np.pi * day / 365 - 1.39)
    ws = np.arccos(np.clip(-np.tan(phi) * np.tan(delta), -1, 1))
    ra = (24 * 60 / np.pi) * 0.0820 * dr * (
        ws * np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.sin(ws))
    mean = (df.T2M_MAX + df.T2M_MIN) / 2
    return (0.0023 * (mean + 17.8) * np.sqrt(df.T2M_MAX - df.T2M_MIN) * 0.408 * ra).clip(lower=0)


def features(df):
    df = df.sort_values(["site", "date"]).copy()
    df["et0_mm"] = estimate_et0(df)
    df["deficit_mm"] = (df.et0_mm - df.PRECTOTCORR).clip(lower=0)
    df["sin_doy"] = np.sin(2 * np.pi * (df.date.dt.dayofyear + 1) / 365.25)
    df["cos_doy"] = np.cos(2 * np.pi * (df.date.dt.dayofyear + 1) / 365.25)
    g = df.groupby("site", sort=False)
    df["et0_lag1"] = g.et0_mm.shift(1)
    df["et0_mean7"] = g.et0_mm.transform(lambda s: s.rolling(7, min_periods=7).mean())
    df["rain_sum7"] = g.PRECTOTCORR.transform(lambda s: s.rolling(7, min_periods=7).sum())
    df["deficit_sum7"] = g.deficit_mm.transform(lambda s: s.rolling(7, min_periods=7).sum())
    df["target_date"] = df.date + pd.Timedelta(days=1)
    df["target_et0"] = g.et0_mm.shift(-1)
    observed_next = g.observed_temperature.shift(-1).eq(True)
    df.loc[~observed_next, "target_et0"] = np.nan
    return df


def metrics(actual, predicted):
    return {"MAE": mean_absolute_error(actual, predicted),
            "MSE": mean_squared_error(actual, predicted),
            "RMSE": np.sqrt(mean_squared_error(actual, predicted))}



def load_model(path=None):
    model_path = path or (OUT / "model.joblib")
    if not model_path.exists():
        raise FileNotFoundError(f"Saved model not found at {model_path}. Run `python pipeline.py` first.")
    return joblib.load(model_path)




def experiment(df, reuse_model=False):
    OUT.mkdir(exist_ok=True)
    usable = df.dropna(subset=["target_et0", "et0_mm", "et0_mean7"])
    dates = np.sort(usable.target_date.unique())
    if len(dates) < 365:
        raise ValueError("Use at least two years of daily data for meaningful evaluation.")
    val_start, test_start = pd.Timestamp(dates[int(len(dates)*0.7)]), pd.Timestamp(dates[int(len(dates)*0.85)])
    train = usable[usable.target_date < val_start]
    val = usable[(usable.target_date >= val_start) & (usable.target_date < test_start)]
    test = usable[usable.target_date >= test_start]
    model_path = OUT / "model.joblib"
    meta_path = OUT / "experiment.json"
    reused = False
    if reuse_model and model_path.exists() and meta_path.exists():
        prev_meta = json.loads(meta_path.read_text())
        if prev_meta.get("features") == FEATURES:
            model = load_model(model_path)
            leaves = prev_meta["selected_max_leaf_nodes"]
            best_mae = prev_meta["validation_MAE"]
            scores = [(c["MAE"], c["leaves"]) for c in prev_meta["validation_candidates"]]
            reused = True

    if not reused:
        scores = []
        # Select a small setting on validation only; test is untouched until selection.
        for leaves in [7, 15]:
            model = make_pipeline(SimpleImputer(strategy="median"), HistGradientBoostingRegressor(
                max_iter=150, max_leaf_nodes=leaves, l2_regularization=2,
                early_stopping=False, random_state=42))
            model.fit(train[FEATURES], train.target_et0)
            scores.append((mean_absolute_error(val.target_et0, model.predict(val[FEATURES])), leaves))
        best_mae, leaves = min(scores)
        model = make_pipeline(SimpleImputer(strategy="median"), HistGradientBoostingRegressor(
            max_iter=150, max_leaf_nodes=leaves, l2_regularization=2,
            early_stopping=False, random_state=42))
        fit = usable[usable.target_date < test_start]
        model.fit(fit[FEATURES], fit.target_et0)
        joblib.dump(model, model_path)

    predictions = test[["site", "date", "target_date", "target_et0"]].copy()
    predictions["Persistence"] = test.et0_mm
    predictions["Seven-day mean"] = test.et0_mean7
    predictions["Gradient boosting"] = model.predict(test[FEATURES]).clip(0)
    rows, regional = [], []
    for name in ["Persistence", "Seven-day mean", "Gradient boosting"]:
        rows.append({"model": name, **metrics(predictions.target_et0, predictions[name])})
        for site, group in predictions.groupby("site"):
            regional.append({"site": site, "model": name, **metrics(group.target_et0, group[name])})
    results = pd.DataFrame(rows)
    results.to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(regional).to_csv(OUT / "metrics_by_site.csv", index=False)
    predictions.to_csv(OUT / "predictions.csv", index=False)
    # Snapshot forecast uses the same pre-test fitted model; no future target is read.
    latest = df.sort_values("date").groupby("site").tail(1).copy()
    latest["forecast_et0_mm"] = model.predict(latest[FEATURES]).clip(0)
    latest.to_csv(OUT / "latest_forecast.csv", index=False)
    meta = {"train_rows": len(train), "validation_rows": len(val), "test_rows": len(test),
        "validation_start": str(val_start.date()), "test_start": str(test_start.date()),
        "test_end": str(test.target_date.max().date()), "selected_max_leaf_nodes": leaves,
        "validation_MAE": best_mae, "validation_candidates": [{"leaves": l, "MAE": m} for m,l in scores],
        "seed": 42, "features": FEATURES, "python": platform.python_version(),
        "evaluation": "Rolling one-day-ahead: observed weather through t predicts ET0 at t+1. Model weights fixed throughout test."}
    (OUT / "experiment.json").write_text(json.dumps(meta, indent=2))
    write_summary(df, results, meta)
    return results


def write_summary(df, results, meta):
    baseline = results.loc[results.model.eq("Persistence"), "MAE"].iloc[0]
    proposed = results.loc[results.model.eq("Gradient boosting"), "MAE"].iloc[0]
    change = 100 * (baseline - proposed) / baseline
    table = results.to_csv(index=False)
    (OUT / "results_summary.md").write_text(f"""# Experimental results

Real NASA POWER data: {len(df):,} daily rows across {df.site.nunique()} representative points,
{df.date.min().date()} to {df.date.max().date()}.
Validation starts {meta['validation_start']}; test: {meta['test_start']} to {meta['test_end']}.
Train/validation/test rows: {meta['train_rows']:,} / {meta['validation_rows']:,} / {meta['test_rows']:,}.

```csv
{table}```

Gradient boosting MAE reduction versus persistence: {change:.2f}% (negative means worse).
These scores evaluate next-day forecasts of a weather-derived ET0 estimate, not actual crop stress.
The target is Hargreaves-Samani ET0 calculated from next-day temperature. Next-day weather is never an input.
Held-out dates are common across all sites. Earlier test observations are allowed as inputs for later one-day forecasts.
The final snapshot is historical, not a live weather service.
""")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default="19910101")
    parser.add_argument("--end", default="20251231")
    parser.add_argument("--csv", type=Path, help="Use an existing weather_raw.csv instead of downloading")
    parser.add_argument("--reuse-model", action="store_true", help="Reuse saved model.joblib instead of retraining")
    args = parser.parse_args()
    DATA.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    raw = pd.read_csv(args.csv) if args.csv else download(args.start, args.end)
    cleaned, quality = clean(raw)
    df = features(cleaned)
    df.to_csv(DATA / "weather.csv", index=False)
    (OUT / "quality.json").write_text(json.dumps(quality, indent=2))
    print(experiment(df, reuse_model=args.reuse_model).to_string(index=False))

if __name__ == "__main__":
    main()
