"""
STEP 3: ML models train + compare (Gujarat Cotton yield)
========================================================
Models: Linear Regression (baseline), Random Forest, XGBoost

Data filters (paper ke Methodology mein likhna):
  - year >= 2003  : Bt cotton aane se pehle (2001-02) ki yield structurally alag thi
  - area >= 5000 ha: bahut chhote cotton area wale district-years noisy hote hain

Extra feature:
  - dist_mean_yield : us district ki training data mein average yield
    (har fold mein sirf training rows se banti hai -> koi data leakage nahi)

Validation (teen tarike, paper mein comparison dikhana):
  (a) Random 5-fold CV       -> zyadatar papers yahi use karte hain (optimistic)
  (b) Leave-One-Year-Out CV  -> poora ek saal test, sabse imaandaar estimate
  (c) Time split             -> train 2003-2018, test 2019+ (real forecasting jaisa)

Chalane ka tarika:
    pip install pandas scikit-learn xgboost matplotlib
    python 3_train_models.py --data final_dataset.csv
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None
    print("xgboost install nahi hai - sirf LR aur RF chalenge (pip install xgboost)")

SEED = 42
TARGET = "yield_kg_ha"
PREFIXES = ("ndvi_", "rain_", "tmax", "tmin", "rh_", "srad")


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return {
        "R2": r2_score(y, p),
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "MAE": mean_absolute_error(y, p),
        "MAPE_%": float(np.mean(np.abs((y - p) / y)) * 100),
    }


def get_models():
    models = {
        "Linear Regression": lambda: make_pipeline(StandardScaler(), LinearRegression()),
        "Random Forest": lambda: RandomForestRegressor(
            n_estimators=500, min_samples_leaf=3, random_state=SEED, n_jobs=-1),
    }
    if XGBRegressor is not None:
        models["XGBoost"] = lambda: XGBRegressor(
            n_estimators=300, learning_rate=0.03, max_depth=3, subsample=0.8,
            colsample_bytree=0.8, min_child_weight=5, random_state=SEED, n_jobs=-1)
    return models


def add_district_mean(tr, te):
    """District ki average yield sirf training rows se (leakage-free)."""
    tr, te = tr.copy(), te.copy()
    m = tr.groupby("district")[TARGET].mean()
    tr["dist_mean_yield"] = tr["district"].map(m)
    te["dist_mean_yield"] = te["district"].map(m).fillna(tr[TARGET].mean())
    return tr, te


def fit_predict(make_model, tr, te, feats):
    tr, te = add_district_mean(tr, te)
    f = feats + ["dist_mean_yield"]
    model = make_model().fit(tr[f], tr[TARGET])
    return model.predict(te[f]), model, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="final_dataset.csv")
    ap.add_argument("--min-year", type=int, default=2003)
    ap.add_argument("--min-area", type=float, default=5000)
    ap.add_argument("--test-from", type=int, default=2019)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    raw = pd.read_csv(a.data).dropna()
    df = raw[(raw["year"] >= a.min_year) & (raw["area_ha"] >= a.min_area)].reset_index(drop=True)
    df["year_trend"] = df["year"] - a.min_year
    feats = [c for c in df.columns if c.startswith(PREFIXES)] + ["year_trend"]
    print(f"Rows: {len(raw)} -> {len(df)} after filters (year>={a.min_year}, area>={a.min_area:.0f} ha)")
    print(f"Districts: {df['district'].nunique()} | Years: {df['year'].min()}-{df['year'].max()}")
    print(f"Features ({len(feats) + 1}): {feats + ['dist_mean_yield']}\n")

    rows, ts_preds = [], {}
    for name, mk in get_models().items():
        # (a) Random 5-fold
        ys, ps = [], []
        for tri, tei in KFold(5, shuffle=True, random_state=SEED).split(df):
            p, _, _ = fit_predict(mk, df.iloc[tri], df.iloc[tei], feats)
            ys += list(df.iloc[tei][TARGET]); ps += list(p)
        rows.append({"Model": name, "Validation": "Random 5-fold CV", **metrics(ys, ps)})

        # (b) Leave-One-Year-Out
        ys, ps = [], []
        for y in sorted(df["year"].unique()):
            tr, te = df[df["year"] != y], df[df["year"] == y]
            p, _, _ = fit_predict(mk, tr, te, feats)
            ys += list(te[TARGET]); ps += list(p)
        rows.append({"Model": name, "Validation": "Leave-One-Year-Out CV", **metrics(ys, ps)})

        # (c) Time split
        tr, te = df[df["year"] < a.test_from], df[df["year"] >= a.test_from]
        p, _, _ = fit_predict(mk, tr, te, feats)
        ts_preds[name] = (te[TARGET].values, p)
        rows.append({"Model": name, "Validation": f"Time split (test {a.test_from}+)",
                     **metrics(te[TARGET], p)})

    res = pd.DataFrame(rows).round(3)
    res.to_csv(os.path.join(a.out, "model_comparison.csv"), index=False)
    print(res.to_string(index=False), "\n")

    loyo = res[res["Validation"] == "Leave-One-Year-Out CV"]
    best = loyo.loc[loyo["R2"].idxmax(), "Model"]
    print(f"Best model (Leave-One-Year-Out R2): {best}")

    # Feature importance (Random Forest / XGBoost, saare data par fit)
    tree_name = best if best != "Linear Regression" else "Random Forest"
    _, tree, f = fit_predict(get_models()[tree_name], df, df.head(1), feats)
    imp = pd.Series(tree.feature_importances_, index=f).sort_values(ascending=False)
    imp.to_csv(os.path.join(a.out, "feature_importance.csv"), header=["importance"])
    plt.figure(figsize=(7, 6))
    imp.head(15)[::-1].plot.barh(color="#2e7d32")
    plt.title(f"Top 15 Feature Importance ({tree_name})")
    plt.xlabel("Importance"); plt.tight_layout()
    plt.savefig(os.path.join(a.out, "feature_importance.png"), dpi=200); plt.close()

    # Anomaly correlation (district ke normal se farak) - paper ka key finding
    anom = df.copy()
    cols = [c for c in feats if c != "year_trend"] + [TARGET]
    for c in cols:
        anom[c] = anom[c] - anom.groupby("district")[c].transform("mean")
    corr = anom[cols].corr()[TARGET].drop(TARGET).sort_values()
    corr.to_csv(os.path.join(a.out, "anomaly_correlation.csv"), header=["r_with_yield_anomaly"])
    plt.figure(figsize=(7, 6))
    corr.plot.barh(color=["#c62828" if v < 0 else "#1565c0" for v in corr])
    plt.axvline(0, color="k", lw=0.8)
    plt.title("Correlation with Yield Anomaly (within-district)")
    plt.xlabel("Pearson r"); plt.tight_layout()
    plt.savefig(os.path.join(a.out, "anomaly_correlation.png"), dpi=200); plt.close()

    # Actual vs predicted (time split, best model)
    yt, pb = ts_preds[best]
    plt.figure(figsize=(6, 6))
    plt.scatter(yt, pb, alpha=0.7, edgecolor="k")
    lim = [min(yt.min(), pb.min()) * 0.9, max(yt.max(), pb.max()) * 1.05]
    plt.plot(lim, lim, "r--", label="Perfect prediction")
    plt.xlim(lim); plt.ylim(lim)
    plt.xlabel("Actual yield (kg/ha)"); plt.ylabel("Predicted yield (kg/ha)")
    r2 = res[(res["Model"] == best) & res["Validation"].str.startswith("Time")]["R2"].iloc[0]
    plt.title(f"{best}: Actual vs Predicted, {a.test_from}+ (R² = {r2:.2f})")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(a.out, "actual_vs_predicted.png"), dpi=200); plt.close()

    # Validation comparison chart
    piv = res.pivot(index="Model", columns="Validation", values="R2")
    piv.plot.bar(figsize=(8, 4.5), rot=0)
    plt.axhline(0, color="k", lw=0.8)
    plt.ylabel("R²"); plt.title("Model R² by Validation Strategy")
    plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig(os.path.join(a.out, "validation_comparison.png"), dpi=200); plt.close()

    # Yield trend
    trend = raw.groupby("year")[TARGET].mean()
    plt.figure(figsize=(8, 4))
    trend.plot(marker="o", color="#1565c0")
    plt.title("Gujarat Cotton: Average District Yield by Year")
    plt.ylabel("Yield (kg/ha)"); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(os.path.join(a.out, "yield_trend.png"), dpi=200); plt.close()

    print(f"\nSab results '{a.out}/' folder mein save ho gaye.")


if __name__ == "__main__":
    main()
