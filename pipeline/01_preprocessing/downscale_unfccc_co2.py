# -*- coding: utf-8 -*-
"""
Created on Wed Nov 26 11:43:00 2025
"""

import pandas as pd
import numpy as np

# ================= Paths =================
CITY_DATA_PATH    = r"data/merged_annex1_v9_sspco2_units_cluster.csv"
NATIONAL_CO2_PATH = r"data/raw/Annex1_co2_exclude.csv"
SSP_CO2_PATH      = r"data/raw/ssp_co2.csv"
OUTPUT_PATH       = r"data/merged_annex1_v9_sspco2_units_cluster_fix0.csv"

# ================= 1. Load =================
print("Step 1: loading data...")
df = pd.read_csv(CITY_DATA_PATH)

# Keep original columns for the output
original_cols = df.columns.tolist()

# Types
df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
df["light_sum"] = pd.to_numeric(df["light_sum"], errors="coerce")

# Sort for interpolation
if "UID" in df.columns:
    df = df.sort_values(by=["UID", "year"])
    
# ================= 2. Interpolate nighttime light =================
print("Step 2: interpolating nighttime light...")
# 0 -> NaN -> interpolate -> 0 (interior gaps only)
df["light_sum"] = df["light_sum"].replace(0, np.nan)
df["light_sum"] = df.groupby("UID")["light_sum"].transform(
    lambda x: x.interpolate(method="linear")
)
df["light_sum"] = df["light_sum"].fillna(0)

# ================= 3. co2 (national downscaling) =================
print("Step 3: national downscaling (co2)...")

# 3.1 National data (wide -> long)
df_nat = pd.read_csv(NATIONAL_CO2_PATH)
year_cols = [str(y) for y in range(2001, 2021)]
df_nat_long = df_nat[['GID_0'] + year_cols].melt(
    id_vars=['GID_0'], 
    value_vars=year_cols, 
    var_name='year', 
    value_name='nat_co2_kt'
)
df_nat_long['year'] = df_nat_long['year'].astype(int)

# 3.2 Merge (adds nat_co2_kt)
df = df.merge(df_nat_long, on=['GID_0', 'year'], how='left')

# 3.3 Denominator and result
df['nat_light_total'] = df.groupby(['GID_0', 'year'])['light_sum'].transform('sum')

df['co2_new'] = 0.0
mask_nat = (df['nat_light_total'] > 0) & (df['nat_co2_kt'].notna())
# Share x (kt -> t)
df.loc[mask_nat, 'co2_new'] = (
    (df.loc[mask_nat, 'light_sum'] / df.loc[mask_nat, 'nat_light_total']) * (df.loc[mask_nat, 'nat_co2_kt'] * 1000)
)

# ================= 4. ssp_co2 (global downscaling) =================
print("Step 4: global downscaling (ssp_co2)...")

# 4.1 SSP data
ssp = pd.read_csv(SSP_CO2_PATH, usecols=["year", "ssp2_co2"])
ssp["year"] = pd.to_numeric(ssp["year"], errors="coerce")
ssp["ssp2_co2"] = pd.to_numeric(ssp["ssp2_co2"], errors="coerce")
ssp = ssp.dropna(subset=["year", "ssp2_co2"]).set_index("year").sort_index()

# Interpolate SSP years
target_years = range(2001, 2021)
ssp = ssp.reindex(ssp.index.union(target_years)).interpolate(method="linear", limit_direction="both")
ssp = ssp.loc[target_years].reset_index().rename(columns={"index": "year"})
ssp["ssp_co2_t"] = ssp["ssp2_co2"] * 1_000_000.0  # Mt -> t

# 4.2 Merge (adds ssp_co2_t)
df = df.merge(ssp[["year", "ssp_co2_t"]], on="year", how="left")

# 4.3 Denominator and result
df['global_light_total'] = df.groupby('year')['light_sum'].transform('sum')

df['ssp_co2_new'] = 0.0
mask_ssp = (df['global_light_total'] > 0) & (df['ssp_co2_t'].notna())
# Share x t
df.loc[mask_ssp, 'ssp_co2_new'] = (
    (df.loc[mask_ssp, 'light_sum'] / df.loc[mask_ssp, 'global_light_total']) * df.loc[mask_ssp, 'ssp_co2_t']
)

# ================= 5. Export =================
print("Step 5: exporting...")

# Keep original columns + co2 + ssp_co2
final_columns = original_cols + ['co2_new', 'ssp_co2_new']

df_final = df[final_columns]

df_final.to_csv(OUTPUT_PATH, index=False)
print(f"Done. Saved to: {OUTPUT_PATH}")