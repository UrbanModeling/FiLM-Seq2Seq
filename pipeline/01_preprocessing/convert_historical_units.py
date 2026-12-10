# -*- coding: utf-8 -*-
"""
Created on Sun Nov 23 17:55:31 2025
"""

import pandas as pd

# 路径
PATH_IN  = r"data/merged_annex1_v9_sspco2.csv"
PATH_OUT = r"data/merged_annex1_v9_sspco2_units.csv"  # 可改名，或和上面一样覆盖

df = pd.read_csv(PATH_IN)

# 1) co2：kt -> t （×1000）
if "co2" in df.columns:
    df["co2"] = df["co2"] * 1000

# 2) 面积：m² -> km² （÷1e6）
area_cols = ["builtup_area", "cropland_area", "forest_area"]
for c in area_cols:
    if c in df.columns:
        df[c] = df[c] / 1_000_000

df.to_csv(PATH_OUT, index=False)
print("Saved to:", PATH_OUT)
