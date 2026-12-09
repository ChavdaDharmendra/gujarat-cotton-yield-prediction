# Gujarat Cotton Yield Prediction (MODIS NDVI + NASA POWER + DES APY)

Code and data for: *Machine Learning-Based Cotton Yield Prediction in Gujarat, India, Using MODIS NDVI and NASA POWER Weather Data* (IJCRETM).

## Contents
- `data/final_dataset.csv` – compiled district-year panel (452 rows, 2001–2022, no missing values); the paper uses 377 rows after filters (year >= 2003, area >= 5,000 ha).
- `data/gujarat_ndvi_monthly.csv`, `data/gujarat_district_centroids.csv` – intermediate inputs.
- `scripts/1_gee_ndvi_gujarat.js` – Google Earth Engine NDVI extraction (MOD13Q1 V6.1, MCD12Q1 cropland mask, FAO GAUL L2).
- `scripts/2_build_dataset.py` – merges APY yield, NDVI and NASA POWER weather (−999 fill values -> missing; complete cases only).
- `scripts/3_train_models.py` – LR / RF / XGBoost; random 5-fold, LOYO, time split; writes `results/`.
- `scripts/sens.py` – hyperparameter sensitivity (LOYO) -> `results/hyperparameter_sensitivity_loyo.csv`.
- `scripts/4_make_paper_figures.py` – 600-dpi figures (PNG + vector PDF) -> `figures/`.

## Reproduce
```
pip install -r requirements.txt
cd scripts
python 3_train_models.py --data ../data/final_dataset.csv --out ../results
python sens.py
python 4_make_paper_figures.py
```
Hyperparameters are fixed (not tuned): RF 500 trees, min_samples_leaf=3; XGBoost 300 rounds, lr 0.03, depth 3, subsample 0.8, colsample 0.8, min_child_weight 5; seed 42.

## Data sources
DES APY portal (data.desagri.gov.in), MODIS MOD13Q1/MCD12Q1 V6.1 (NASA LP DAAC via Google Earth Engine), FAO GAUL 2015, NASA POWER (power.larc.nasa.gov). Accessed November 2026.

## Licence
Code: MIT. Compiled dataset: CC BY 4.0 (underlying sources keep their own terms).
