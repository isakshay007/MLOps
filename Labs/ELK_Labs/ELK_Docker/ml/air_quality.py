"""
Model and drift-detection logic for the NYC air quality monitoring pipeline.
Plain functions with no logging or I/O side effects, so they can be unit tested.

The table has one row per neighbourhood (UHF42 area), season and year, with that period's
average NO2 and PM2.5. The model predicts PM2.5 from NO2, season and borough.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score

RAW_CSV = Path(__file__).resolve().parent.parent / "logstash_ingest_data" / "Air_Quality.csv"
POLLUTANTS = {"Fine Particulate Matter (PM2.5)": "pm25", "Nitrogen Dioxide (NO2)": "no2"}
# The first digit of a UHF42 area id is its borough
BOROUGHS = {"1": "Bronx", "2": "Brooklyn", "3": "Manhattan", "4": "Queens", "5": "Staten Island"}
FEATURES = ["no2", "season", "borough"]
TARGET = "pm25"
DRIFT_FEATURES = ["no2", "pm25"]
MODEL_PARAMS = {"n_estimators": 200, "max_depth": 2, "learning_rate": 0.05, "random_state": 42}
# PSI rule of thumb: < 0.1 stable, 0.1-0.25 moderate shift, >= 0.25 major shift
PSI_MODERATE, PSI_MAJOR = 0.1, 0.25


def load_table(path=RAW_CSV):
    """
    Turn the raw long-format CSV into one row per (area, season, year) with no2 and pm25.
    Winter periods span two years (e.g. "Winter 2008-09"); they count towards the later year.
    """
    raw = pd.read_csv(path)
    seasonal = raw[(raw["Geo Type Name"] == "UHF42")
                   & raw["Name"].isin(POLLUTANTS)
                   & raw["Time Period"].str.match(r"(Summer|Winter) ")].copy()
    if seasonal.empty:
        raise ValueError(f"No seasonal UHF42 PM2.5/NO2 rows in {path}")
    seasonal["pollutant"] = seasonal["Name"].map(POLLUTANTS)
    seasonal["season"] = seasonal["Time Period"].str.split().str[0].str.lower()
    seasonal["year"] = (pd.to_datetime(seasonal["Start_Date"], format="%m/%d/%Y").dt.year
                        + (seasonal["season"] == "winter").astype(int))
    table = (seasonal.pivot_table(index=["Geo Join ID", "Geo Place Name", "season", "year"],
                                  columns="pollutant", values="Data Value")
             .reset_index()
             .rename(columns={"Geo Join ID": "area_id", "Geo Place Name": "area"})
             .dropna(subset=["no2", "pm25"]))
    table.columns.name = None
    table["borough"] = table["area_id"].astype(str).str[0].map(BOROUGHS)
    return table.sort_values(["year", "area_id", "season"]).reset_index(drop=True)


def encode(table):
    """One-hot encode season and borough with a fixed column set, so every year gets the same columns."""
    X = pd.DataFrame({"no2": table["no2"].astype(float)})
    for season in ("summer", "winter"):
        X[f"season_{season}"] = (table["season"] == season).astype(float)
    for borough in BOROUGHS.values():
        X[f"borough_{borough}"] = (table["borough"] == borough).astype(float)
    return X


def train(table, years):
    """
    Fit a Gradient Boosting regressor on the given years.
    Returns:
        (model, info): info has the training years, row count and 5-fold CV MAE.
    """
    rows = table[table["year"].isin(years)]
    X, y = encode(rows), rows[TARGET]
    cv_mae = -cross_val_score(GradientBoostingRegressor(**MODEL_PARAMS), X, y, cv=5,
                              scoring="neg_mean_absolute_error").mean()
    model = GradientBoostingRegressor(**MODEL_PARAMS).fit(X, y)
    return model, {"train_years": [int(y) for y in years], "rows": len(rows), "cv_mae": round(float(cv_mae), 3)}


def evaluate(model, rows):
    """MAE, RMSE, R² and bias (mean of prediction minus actual) on one batch."""
    pred = model.predict(encode(rows))
    actual = rows[TARGET].to_numpy()
    return {
        "rows": len(rows),
        "mae": round(float(mean_absolute_error(actual, pred)), 3),
        "rmse": round(float(np.sqrt(mean_squared_error(actual, pred))), 3),
        "r2": round(float(r2_score(actual, pred)), 3),
        "bias": round(float((pred - actual).mean()), 3),
    }


def psi(reference, current, bins=10):
    """
    Population Stability Index: how much the distribution of `current` has moved away from
    `reference`. Bins are the reference's deciles; empty bins are floored to avoid log(0).
    """
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    ref = np.clip(np.histogram(reference, edges)[0] / len(reference), 1e-4, None)
    cur = np.clip(np.histogram(current, edges)[0] / len(current), 1e-4, None)
    return float(((cur - ref) * np.log(cur / ref)).sum())


def drift_level(psi_value):
    if psi_value >= PSI_MAJOR:
        return "major"
    if psi_value >= PSI_MODERATE:
        return "moderate"
    return "none"


def check_drift(reference, current, feature):
    """Compare one feature's batch distribution with the reference using PSI and a two-sample KS test."""
    ref, cur = reference[feature].to_numpy(), current[feature].to_numpy()
    ks = ks_2samp(ref, cur)
    value = psi(ref, cur)
    return {
        "feature": feature,
        "psi": round(value, 4),
        "ks_statistic": round(float(ks.statistic), 4),
        "ks_pvalue": float(f"{ks.pvalue:.3g}"),
        "reference_mean": round(float(ref.mean()), 3),
        "current_mean": round(float(cur.mean()), 3),
        "mean_change_pct": round(float((cur.mean() - ref.mean()) / ref.mean() * 100), 1),
        "drift_level": drift_level(value),
    }
