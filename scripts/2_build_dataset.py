"""
STEP 2: Final ML dataset banana (Gujarat Cotton)
================================================
Yeh script 3 cheezein karti hai:
  1. NASA POWER se har district ka monthly weather download (free, no login)
  2. GEE wali NDVI CSV se season features banana
  3. APY (Ministry of Agriculture) cotton yield data clean karke sab merge karna

Output: final_dataset.csv  (1 row = 1 district x 1 year)

Chalane ka tarika (same folder mein teeno input files rakho):
    pip install pandas requests
    python 2_build_dataset.py --apy apy_gujarat_cotton.csv

Optional arguments:
    --ndvi gujarat_ndvi_monthly.csv          (GEE output)
    --centroids gujarat_district_centroids.csv (GEE output)
    --start 2001 --end 2023
    --production-unit auto|tonnes|bales      (cotton aksar "bales" mein hota hai, 1 bale = 170 kg)
"""

import argparse
import difflib
import json
import os
import re
import sys
import time
import calendar

import pandas as pd

try:
    import requests
except ImportError:  # requests sirf weather download ke liye chahiye
    requests = None

POWER_URL = "https://power.larc.nasa.gov/api/temporal/monthly/point"
POWER_PARAMS = ["PRECTOTCORR", "T2M_MAX", "T2M_MIN", "RH2M", "ALLSKY_SFC_SW_DWN"]
CACHE_DIR = "weather_cache"
BALE_KG = 170.0

MONTH_NAMES = {6: "jun", 7: "jul", 8: "aug", 9: "sep", 10: "oct", 11: "nov"}

# --------------------------------------------------------------------------
# District name matching (APY aur GAUL mein spelling alag hoti hai)
# --------------------------------------------------------------------------
ALIASES = {
    "ahmedabad": "ahmadabad",
    "dohad": "dahod",
    "thedangs": "dang", "dangs": "dang",
    "kutch": "kachchh", "kachh": "kachchh", "kachchha": "kachchh",
    "mehsana": "mahesana",
    "panchmahal": "panchmahals",
    "baroda": "vadodara",
    "banaskanth": "banaskantha",
    "sabarkanth": "sabarkantha",
    "aravali": "aravalli", "arvalli": "aravalli",
    "chhotaudepur": "chhotaudaipur",
    "devbhoomidwarka": "devbhumidwarka", "dwarka": "devbhumidwarka",
    "morvi": "morbi",
    "dang": "dang",
}

# Naye districts (2013 ke baad bane) -> parent district (agar GAUL mein naya district nahi hai)
PARENT = {
    "aravalli": "sabarkantha",
    "botad": "bhavnagar",
    "chhotaudaipur": "vadodara",
    "devbhumidwarka": "jamnagar",
    "girsomnath": "junagadh",
    "mahisagar": "panchmahals",
    "morbi": "rajkot",
    "tapi": "surat",
    "narmada": "bharuch",
    "navsari": "valsad",
    "anand": "kheda",
    "patan": "mahesana",
    "porbandar": "junagadh",
}


def norm(name):
    key = re.sub(r"[^a-z]", "", str(name).lower())
    return ALIASES.get(key, key)


def match_district(apy_name, gaul_keys):
    """APY district name -> GAUL district key (ya None)."""
    k = norm(apy_name)
    seen = set()
    while k and k not in seen:
        seen.add(k)
        if k in gaul_keys:
            return k
        close = difflib.get_close_matches(k, gaul_keys, n=1, cutoff=0.85)
        if close:
            return close[0]
        k = PARENT.get(k)  # parent district try karo
    return None


# --------------------------------------------------------------------------
# 1. Weather (NASA POWER)
# --------------------------------------------------------------------------
def fetch_power(district, lat, lon, start, end):
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"{norm(district)}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    if requests is None:
        sys.exit("requests install karo: pip install requests")
    params = {
        "parameters": ",".join(POWER_PARAMS),
        "community": "AG",
        "longitude": round(float(lon), 4),
        "latitude": round(float(lat), 4),
        "start": start,
        "end": end,
        "format": "JSON",
    }
    for attempt in range(4):
        try:
            r = requests.get(POWER_URL, params=params, timeout=120)
            r.raise_for_status()
            data = r.json()["properties"]["parameter"]
            with open(path, "w") as f:
                json.dump(data, f)
            time.sleep(1)  # NASA server par load kam rakhne ke liye
            return data
        except Exception as e:  # noqa: BLE001
            print(f"   retry {attempt + 1} for {district}: {e}")
            time.sleep(5 * (attempt + 1))
    sys.exit(f"Weather download fail hua: {district}")


def weather_features(centroids, start, end):
    rows = []
    for _, c in centroids.iterrows():
        print(f"Weather: {c['district']}")
        data = fetch_power(c["district"], c["lat"], c["lon"], start, end)
        for year in range(start, end + 1):
            def val(param, m):
                v = data.get(param, {}).get(f"{year}{m:02d}")
                return None if v is None or v == -999 else float(v)

            row = {"gkey": norm(c["district"]), "year": year}
            # Monthly rainfall (mm/day x days = mm)
            for m in [6, 7, 8, 9, 10]:
                v = val("PRECTOTCORR", m)
                row[f"rain_{MONTH_NAMES[m]}"] = None if v is None else v * calendar.monthrange(year, m)[1]
            rains = [row[f"rain_{MONTH_NAMES[m]}"] for m in [6, 7, 8, 9]]
            row["rain_total_jun_sep"] = None if None in rains else sum(rains)
            # Season averages (Jun-Oct)
            for param, col in [("T2M_MAX", "tmax_mean"), ("T2M_MIN", "tmin_mean"),
                               ("RH2M", "rh_mean"), ("ALLSKY_SFC_SW_DWN", "srad_mean")]:
                vals = [val(param, m) for m in [6, 7, 8, 9, 10]]
                vals = [v for v in vals if v is not None]
                row[col] = sum(vals) / len(vals) if vals else None
            row["tmax_jun"] = val("T2M_MAX", 6)   # sowing time heat
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# 2. NDVI features
# --------------------------------------------------------------------------
def ndvi_features(ndvi):
    ndvi = ndvi.dropna(subset=["ndvi"]).copy()
    ndvi["gkey"] = ndvi["district"].map(norm)
    wide = ndvi.pivot_table(index=["gkey", "year"], columns="month", values="ndvi")
    wide.columns = [f"ndvi_{MONTH_NAMES.get(int(m), m)}" for m in wide.columns]
    wide["ndvi_max"] = wide.max(axis=1)
    wide["ndvi_mean"] = wide.mean(axis=1)
    wide["ndvi_sum"] = wide.filter(like="ndvi_").drop(columns=["ndvi_max", "ndvi_mean"]).sum(axis=1)
    return wide.reset_index()


# --------------------------------------------------------------------------
# 3. APY yield data
# --------------------------------------------------------------------------
def find_col(df, *keywords, required=True):
    for col in df.columns:
        low = col.lower()
        if all(k in low for k in keywords):
            return col
    if required:
        sys.exit(f"APY file mein column nahi mila: {keywords}. Columns: {list(df.columns)}")
    return None


def parse_year(v):
    m = re.search(r"(19|20)\d{2}", str(v))
    return int(m.group(0)) if m else None


def read_desagri_report(path):
    """DES portal ka 'horizontal_crop_vertical_year_report.xls' (asal mein HTML table)
    -> long format: State, District, Crop, Year, Season, Area, Production, Unit"""
    table = pd.read_html(path)[0]
    id_cols = [c for c in table.columns if str(c[0]).strip() in ("State", "District", "Year")]
    rows = []
    for _, r in table.iterrows():
        base = {str(c[0]).strip(): re.sub(r"^\s*\d+\.\s*", "", str(r[c])).strip() for c in id_cols}
        groups = {}
        for c in table.columns:
            if c in id_cols:
                continue
            crop_name, season, metric = (str(x).strip() for x in c)
            groups.setdefault((crop_name, season), {})[metric] = r[c]
        for (crop_name, season), m in groups.items():
            area = next((v for k, v in m.items() if k.lower().startswith("area")), None)
            prod_key = next((k for k in m if k.lower().startswith("production")), None)
            if prod_key is None or pd.isna(area) or pd.isna(m[prod_key]):
                continue
            unit = re.search(r"\((.*?)\)", prod_key)
            rows.append({**base, "Crop": crop_name, "Season": season, "Area": area,
                         "Production": m[prod_key], "Unit": unit.group(1) if unit else ""})
    return pd.DataFrame(rows)


def read_apy_any(path):
    with open(path, "rb") as f:
        head = f.read(2000).decode("utf-8", "ignore").lower()
    if "<table" in head or "<html" in head:
        print("DES portal report (HTML/.xls) detected")
        return read_desagri_report(path)
    if path.lower().endswith((".xls", ".xlsx")):
        return pd.read_excel(path)
    return pd.read_csv(path)


def load_apy(path, crop, production_unit, gaul_keys):
    df = read_apy_any(path)
    df.columns = [str(c).strip() for c in df.columns]

    c_state = find_col(df, "state", required=False)
    c_dist = find_col(df, "district")
    c_crop = find_col(df, "crop", required=False)
    c_year = find_col(df, "year")
    c_season = find_col(df, "season", required=False)
    c_area = find_col(df, "area")
    c_prod = find_col(df, "production")
    c_unit = find_col(df, "unit", required=False)

    if c_state:
        df = df[df[c_state].astype(str).str.lower().str.contains("gujarat")]
    if c_crop:
        df = df[df[c_crop].astype(str).str.lower().str.contains(crop.lower())]
    if df.empty:
        sys.exit("Filter ke baad APY data khaali hai - state/crop names check karo.")

    df = df.assign(
        year=df[c_year].map(parse_year),
        area_ha=pd.to_numeric(df[c_area], errors="coerce"),
        production=pd.to_numeric(df[c_prod], errors="coerce"),
        season=df[c_season].astype(str).str.strip().str.lower() if c_season else "kharif",
        apy_district=df[c_dist].astype(str).str.strip(),
    ).dropna(subset=["year", "area_ha", "production"])
    df = df[df["area_ha"] > 0]

    # Season priority: Kharif > Whole Year > Total (double counting se bachne ke liye)
    prio = {"kharif": 0, "whole year": 1, "total": 2}
    df["prio"] = df["season"].map(lambda s: next((v for k, v in prio.items() if k in s), 9))
    df = df[df["prio"] < 9]
    df = df[df["prio"] == df.groupby(["apy_district", "year"])["prio"].transform("min")]

    # Production unit -> kg
    unit = production_unit
    if unit == "auto":
        if c_unit and df[c_unit].astype(str).str.lower().str.contains("bale").any():
            unit = "bales"
        else:
            ratio = (df["production"] / df["area_ha"]).median()
            unit = "bales" if ratio > 1.5 else "tonnes"
        print(f"Production unit (auto-detected): {unit}  -- galat lage to --production-unit use karo")
    df["production_kg"] = df["production"] * (BALE_KG if unit == "bales" else 1000.0)

    # District matching -> GAUL district
    df["gkey"] = df["apy_district"].map(lambda n: match_district(n, gaul_keys))
    unmatched = sorted(df.loc[df["gkey"].isna(), "apy_district"].unique())
    if unmatched:
        print("WARNING - yeh APY districts match nahi hue (ALIASES mein add karo):", unmatched)
    df = df.dropna(subset=["gkey"])

    # Naye district parent mein merge -> area aur production sum, phir yield
    agg = df.groupby(["gkey", "year"], as_index=False)[["area_ha", "production_kg"]].sum()
    agg["yield_kg_ha"] = agg["production_kg"] / agg["area_ha"]
    return agg


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apy", required=True, help="APY crop data CSV (DES / Dataful / Kaggle)")
    ap.add_argument("--ndvi", default="gujarat_ndvi_monthly.csv")
    ap.add_argument("--centroids", default="gujarat_district_centroids.csv")
    ap.add_argument("--crop", default="cotton")
    ap.add_argument("--start", type=int, default=2001)
    ap.add_argument("--end", type=int, default=2023)
    ap.add_argument("--production-unit", default="auto", choices=["auto", "tonnes", "bales"])
    ap.add_argument("--out", default="final_dataset.csv")
    a = ap.parse_args()

    centroids = pd.read_csv(a.centroids)
    gaul_names = dict(zip(centroids["district"].map(norm), centroids["district"]))
    gaul_keys = list(gaul_names)
    print(f"{len(gaul_keys)} GAUL districts loaded")

    weather = weather_features(centroids, a.start, a.end)
    ndvi = ndvi_features(pd.read_csv(a.ndvi))
    apy = load_apy(a.apy, a.crop, a.production_unit, gaul_keys)

    final = (apy.merge(ndvi, on=["gkey", "year"], how="inner")
                .merge(weather, on=["gkey", "year"], how="inner"))
    final.insert(0, "district", final["gkey"].map(gaul_names))
    final = final.drop(columns=["gkey"]).sort_values(["district", "year"])

    # Outliers hatao (data entry errors): Gujarat cotton lint yield normally 100-1500 kg/ha
    before = len(final)
    final = final[(final["yield_kg_ha"] > 50) & (final["yield_kg_ha"] < 2500)]
    final = final.dropna()
    print(f"Removed {before - len(final)} outlier/missing rows")

    final.to_csv(a.out, index=False)
    print(f"\nSaved {a.out}: {len(final)} rows, {final['district'].nunique()} districts, "
          f"years {final['year'].min()}-{final['year'].max()}")
    print(final["yield_kg_ha"].describe().round(1))


if __name__ == "__main__":
    main()
