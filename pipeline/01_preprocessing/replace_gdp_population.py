# -*- coding: utf-8 -*-
"""
Created on Wed Mar  5 2025
Target: merge POP and GDP into the admin table (m95v19_admin1) by UID, year, scenario
"""

import pandas as pd
import os

# ----------------------------
# 1. Paths
# ----------------------------
# Target table
target_file = r"output/v19_final/results/m95v19_admin1.csv"
# Source table
source_file = r"output/v19_final/results/m101fv191.csv"
# Output
output_file = r"output/v19_final/results/m95v19_gp.csv"

# ----------------------------
# 2. Load
# ----------------------------
print("Loading CSV files...")
df_target = pd.read_csv(target_file)
df_source = pd.read_csv(source_file)

# ----------------------------
# 3. Preprocess
# ----------------------------
# Lower-case source column names
rename_dict = {}
if 'GDP' in df_source.columns: rename_dict['GDP'] = 'gdp'
if 'POP' in df_source.columns: rename_dict['POP'] = 'pop'
if rename_dict:
    df_source = df_source.rename(columns=rename_dict)

# Drop old pop/gdp columns to avoid _x/_y suffixes
cols_to_drop = [c for c in ['pop', 'gdp'] if c in df_target.columns]
if cols_to_drop:
    print(f"Dropping old columns: {cols_to_drop}")
    df_target = df_target.drop(columns=cols_to_drop)

# ----------------------------
# 4. Merge on (UID, year, scenario)
# ----------------------------
print(f"Merging on [UID, year, scenario]...")

df_merged = pd.merge(
    df_target,
    df_source[['UID', 'year', 'scenario', 'pop', 'gdp']],
    on=['UID', 'year', 'scenario'],
    how='left'
)

# ----------------------------
# 5. Save
# ----------------------------
print(f"Saving to: {output_file}")
df_merged.to_csv(output_file, index=False, float_format="%.8f")

print("\n--- Done ---")
print(f"Rows: {len(df_merged)}")
print(f"Columns: {list(df_merged.columns)}")

# Check for missing values after merge
nan_count = df_merged['gdp'].isna().sum()
if nan_count > 0:
    print(f"Note: {nan_count} rows have missing gdp; check UID/year/scenario keys.")