"""STEP 4: Publication-quality figures (600 dpi, uniform style, single-column width 3.3 in).
Run after 3_train_models.py:  python 4_make_paper_figures.py
Writes PNG (600 dpi) + PDF (vector) to ../figures/."""
import importlib.util, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("tm", os.path.join(HERE, "3_train_models.py"))
tm = importlib.util.module_from_spec(spec); spec.loader.exec_module(tm)

OUT = os.path.join(HERE, "..", "figures"); os.makedirs(OUT, exist_ok=True)
DATA = os.path.join(HERE, "..", "data", "final_dataset.csv")
RES = os.path.join(HERE, "..", "results")
W = 3.3  # inches (one column)
BLUE, RED, GREEN, GREY = "#1f5fa8", "#b3261e", "#2e7d32", "#555555"
plt.rcParams.update({"font.family": ["Liberation Serif", "DejaVu Serif"], "font.size": 8,
    "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 600})

def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=600, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)

LABEL = lambda s: (s.replace("ndvi_", "NDVI ").replace("rain_total_jun_sep", "Rain Jun–Sep (total)")
    .replace("rain_", "Rain ").replace("tmax_mean", "Tmax (mean)").replace("tmin_mean", "Tmin (mean)")
    .replace("tmax_jun", "Tmax (June)").replace("rh_mean", "RH (mean)").replace("srad_mean", "Solar radiation (mean)")
    .replace("year_trend", "Year trend").replace("dist_mean_yield", "District mean yield")
    .replace("NDVI jun", "NDVI Jun").replace("NDVI jul", "NDVI Jul").replace("NDVI aug", "NDVI Aug")
    .replace("NDVI sep", "NDVI Sep").replace("NDVI oct", "NDVI Oct").replace("NDVI nov", "NDVI Nov")
    .replace("NDVI max", "NDVI (seasonal max)").replace("NDVI mean", "NDVI (seasonal mean)").replace("NDVI sum", "NDVI (seasonal sum)")
    .replace("Rain jun", "Rain Jun").replace("Rain jul", "Rain Jul").replace("Rain aug", "Rain Aug")
    .replace("Rain sep", "Rain Sep").replace("Rain oct", "Rain Oct"))

raw = pd.read_csv(DATA).dropna()
df = raw[(raw.year >= 2003) & (raw.area_ha >= 5000)].reset_index(drop=True); df["year_trend"] = df.year - 2003
feats = [c for c in df.columns if c.startswith(tm.PREFIXES)] + ["year_trend"]

# ---- Fig 1 flowchart
def fig1():
    fig, ax = plt.subplots(figsize=(W, 4.4)); ax.set_xlim(-1, 101); ax.set_ylim(-2, 131); ax.axis("off")
    def box(x, y, w, h, title, lines, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.5", fc=fc, ec="black", lw=0.7))
        n = len(lines); top = y + h - 3.2
        ax.text(x + w/2, top, title, ha="center", va="center", fontweight="bold", fontsize=7)
        for i, l in enumerate(lines): ax.text(x + w/2, top - 4.6*(i+1), l, ha="center", va="center", fontsize=6.1)
    def arrow(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="black"))
    c1, c2, c3 = "#dce8f5", "#e2f0dc", "#fdeed6"; c4 = "#f3dfea"
    box(1, 100, 30, 28, "Crop statistics", ["DES APY portal", "Cotton (lint) area", "and production"], c1)
    box(35, 100, 30, 28, "Satellite data", ["MODIS MOD13Q1", "NDVI, 250 m,", "16-day (GEE)"], c1)
    box(69, 100, 30, 28, "Weather data", ["NASA POWER", "Rain, Tmax, Tmin,", "RH, solar radiation"], c1)
    for x in (16, 50, 84): arrow(x, 99, 50 if x != 50 else 50, 90.5) if False else None
    arrow(16, 99, 30, 91); arrow(50, 99, 50, 91); arrow(84, 99, 70, 91)
    box(4, 62, 92, 28, "Pre-processing and quality control",
        ["Bales → kg (1 bale = 170 kg); yield = production / area",
         "Cropland and quality masks; monthly max-NDVI composites",
         "District aggregation (FAO GAUL L2); new districts → parent",
         "Missing values: −999 → missing; incomplete rows dropped",
         "QC: drop 2021, 2001–02, area < 5,000 ha, yield outliers"], c2)
    arrow(50, 61, 50, 56)
    box(4, 35, 92, 20, "Feature engineering (22 predictors)",
        ["Monthly NDVI (Jun–Nov); NDVI max, mean, sum;", "rainfall (Jun–Oct); Tmax, Tmin, RH, radiation;", "June Tmax; year trend; district mean yield"], c3)
    arrow(50, 34, 50, 30)
    box(4, 19, 92, 10.5, "Models (fixed hyperparameters)", ["Linear Regression · Random Forest · XGBoost"], c3)
    arrow(50, 18, 50, 15)
    box(4, 0, 92, 14.5, "Validation and evaluation", ["Random 5-fold · LOYO · time split (2019–2022)", "R², RMSE, MAE, MAPE · importance · anomalies"], c4)
    save(fig, "fig1_methodology_flowchart")

# ---- Fig 2 state yield trend (area-weighted)
def fig2():
    g = raw.groupby("year").apply(lambda d: d.production_kg.sum() / d.area_ha.sum(), include_groups=False)
    fig, ax = plt.subplots(figsize=(W, 1.9))
    ax.plot(g.index, g.values, "o-", color=BLUE, ms=3, lw=1)
    ax.axvspan(2000.5, 2002.5, color="#cccccc", alpha=0.5, lw=0); ax.text(2001.5, g.max()*0.99, "pre-Bt\n(excluded)", ha="center", va="top", fontsize=6)
    ax.set_xlabel("Year"); ax.set_ylabel("Yield (kg/ha)"); ax.grid(alpha=0.3, lw=0.4)
    ax.set_xticks(range(2002, 2023, 4)); save(fig, "fig2_state_yield_trend")
    return g

# ---- Fig 3 observed vs predicted (RF time split)
def fig3():
    mk = tm.get_models()["Random Forest"]
    tr, te = df[df.year < 2019], df[df.year >= 2019]
    p, _, _ = tm.fit_predict(mk, tr, te, feats); y = te[tm.TARGET].values
    from sklearn.metrics import r2_score
    fig, ax = plt.subplots(figsize=(W, 3.1))
    yrs = sorted(te.year.unique()); cols = ["#1f5fa8", "#2e7d32", "#c77700", "#8e24aa"]
    for yr, c in zip(yrs, cols):
        m = (te.year == yr).values; ax.scatter(y[m], p[m], s=14, color=c, edgecolor="k", lw=0.3, alpha=0.85, label=str(yr))
    lim = [min(y.min(), p.min())*0.9, max(y.max(), p.max())*1.05]
    ax.plot(lim, lim, "--", color=RED, lw=0.9, label="1:1 line"); ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    ax.set_xlabel("Observed yield (kg/ha)"); ax.set_ylabel("Predicted yield (kg/ha)")
    ax.text(0.04, 0.96, f"Random Forest, $R^2$ = {r2_score(y, p):.2f}\nn = {len(y)} district-years", transform=ax.transAxes, va="top", fontsize=7)
    ax.legend(loc="lower right", frameon=False, ncol=1, fontsize=6.5); ax.grid(alpha=0.3, lw=0.4); save(fig, "fig3_observed_vs_predicted")

# ---- Fig 4 anomaly correlation
def fig4():
    c = pd.read_csv(os.path.join(RES, "anomaly_correlation.csv"), index_col=0).iloc[:, 0].sort_values()
    fig, ax = plt.subplots(figsize=(W, 3.7))
    ax.barh([LABEL(i) for i in c.index], c.values, color=[RED if v < 0 else BLUE for v in c], height=0.7)
    ax.axvline(0, color="k", lw=0.6); ax.set_xlabel("Pearson r with yield anomaly"); ax.tick_params(axis="y", length=0)
    for i, v in enumerate(c.values): ax.text(v + (0.008 if v >= 0 else -0.008), i, f"{v:.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=6)
    ax.set_xlim(-0.26, 0.38); save(fig, "fig4_anomaly_correlation")

# ---- Fig 5 feature importance
def fig5():
    s = pd.read_csv(os.path.join(RES, "feature_importance.csv"), index_col=0).iloc[:, 0].sort_values(ascending=False).head(12)[::-1]
    fig, ax = plt.subplots(figsize=(W, 2.7))
    ax.barh([LABEL(i) for i in s.index], s.values, color=GREEN, height=0.7); ax.tick_params(axis="y", length=0)
    for i, v in enumerate(s.values): ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=6)
    ax.set_xlabel("Impurity-based importance"); ax.set_xlim(0, 0.44); save(fig, "fig5_feature_importance")

if __name__ == "__main__":
    fig1(); g = fig2(); fig3(); fig4(); fig5(); print(g.round(0).to_dict())
