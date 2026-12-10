# -*- coding: utf-8 -*-
"""
Created on Sun Nov 23 18:04:54 2025
"""

import pandas as pd

PATH_IN  = r"data/SSP_v4_co2.csv"
PATH_OUT = r"data/SSP_v4_co2_units.csv"

df = pd.read_csv(PATH_IN)

# Numeric types
df["Value"] = pd.to_numeric(df["Value"], errors="coerce")

var = df["Variable"].astype(str).str.lower()

# 1) gdp: million -> units (x1e6)
mask_gdp = (var == "gdp")
df.loc[mask_gdp, "Value"] *= 1_000_000

# 2) pop: million -> persons (x1e6)
mask_pop = (var == "pop")
df.loc[mask_pop, "Value"] *= 1_000_000

# 3) builtup_area / cropland_area / forest_area: million ha -> km²
#    1 ha = 0.01 km², 1 million ha = 1e6 * 0.01 = 1e4 km²
area_vars = {"builtup_area", "cropland_area", "forest_area"}
mask_area = var.isin(area_vars)
df.loc[mask_area, "Value"] *= 10_000

# 4) ssp_co2 / ssp_co2_total: Mt -> t (x1e6)
co2_vars = {"ssp_co2", "ssp_co2_total"}
mask_co2 = var.isin(co2_vars)
df.loc[mask_co2, "Value"] *= 1_000_000

df.to_csv(PATH_OUT, index=False)
print("Saved to:", PATH_OUT)
