# -*- coding: utf-8 -*-
"""
Created on Wed Nov 26 11:33:37 2025
"""

import pandas as pd
import numpy as np

# ================= Paths =================
SSP_PATH  = r"data/raw/ssp_co2.csv"  # year, ssp2_co2 (Mt)
V9_PATH   = r"data/merged_annex1_v9.csv"
OUT_PATH  = r"data/merged_annex1_v9_sspco2.csv"

# ================= 1. Global SSP2 CO2 =================
print("Loading SSP data...")
ssp = pd.read_csv(SSP_PATH, usecols=["year", "ssp2_co2"])
ssp["year"] = pd.to_numeric(ssp["year"], errors="coerce")
ssp["ssp2_co2"] = pd.to_numeric(ssp["ssp2_co2"], errors="coerce")

# Clean and index
ssp = ssp.dropna(subset=["year", "ssp2_co2"]).set_index("year").sort_index()

# Interpolate to 2001-2020
target_years = range(2001, 2021)
ssp = ssp.reindex(ssp.index.union(target_years)).interpolate(method="linear", limit_direction="both")
ssp = ssp.loc[target_years].reset_index().rename(columns={"index": "year"})

# Mt -> t
ssp["ssp2_co2_t"] = ssp["ssp2_co2"] * 1_000_000.0 

# ================= 2. Interpolate city data =================
print("Loading city data and interpolating...")
df = pd.read_csv(V9_PATH)
df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
df["light_sum"] = pd.to_numeric(df["light_sum"], errors="coerce")

# Sort by city and year
if "UID" in df.columns:
    df = df.sort_values(by=["UID", "year"])
else:
    print("Warning: no UID column; assuming rows are sorted by city")

# 1. Treat 0 as missing
df["light_sum"] = df["light_sum"].replace(0, np.nan)

# 2. Linear interpolation per city (ends are not filled)
df["light_sum"] = df.groupby("UID")["light_sum"].transform(
    lambda x: x.interpolate(method="linear")
)

# 3. Restore remaining NaN (ends) to 0
df["light_sum"] = df["light_sum"].fillna(0)

# ================= 3. Downscale by light_sum =================
print("Computing city SSP CO2 (t)...")

# 2001-2020 only
mask_years = df["year"].isin(target_years)

# Annual global light total (denominator)
df.loc[mask_years, "global_year_light_sum"] = df.loc[mask_years].groupby("year")["light_sum"].transform("sum")

# Merge SSP totals
df = df.merge(ssp[["year", "ssp2_co2_t", "ssp2_co2"]], on="year", how="left")

df["ssp_co2"] = 0.0

# City share of global light x global CO2 (t)
# Avoid division by zero
valid_calc_mask = mask_years & (df["global_year_light_sum"] > 0)

df.loc[valid_calc_mask, "ssp_co2"] = (
    (df.loc[valid_calc_mask, "light_sum"] / df.loc[valid_calc_mask, "global_year_light_sum"]) * df.loc[valid_calc_mask, "ssp2_co2_t"]
)

# Keep the original Mt total as ssp_co2_total
df = df.rename(columns={"ssp2_co2": "ssp_co2_total_mt"})

# ================= 4. Export =================
# Drop helper columns
cols_to_drop = ["global_year_light_sum", "ssp2_co2_t"]
df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])

print(f"Saving to: {OUT_PATH}")
df.to_csv(OUT_PATH, index=False, float_format="%.4f")
print("Done.")