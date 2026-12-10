# -*- coding: utf-8 -*-
"""
Created on Tue Jan 27 01:27:36 2026
"""

import pandas as pd

# Load projections
df_pred = pd.read_csv(r"output/v19_final/results/m95v19_gp.csv")

# Optionally filter to one year/scenario (e.g. 2050, BAU)
df_target = df_pred[(df_pred['year'] == 2050) & (df_pred['scenario'] == 'BAU')].copy()

# Per-capita emissions (pop > 0 only)
df_target = df_target[df_target['pop'] > 0].copy()
df_target['per_capita'] = df_target['co2_mu'] / df_target['pop']

# Counts
count_gt_10 = (df_target['per_capita'] > 10).sum()
count_gt_100 = (df_target['per_capita'] > 500).sum()
count_lt_0 = (df_target['per_capita'] < -500).sum()

# Report
print("-" * 30)
print(f"Results ({df_target['year'].unique()} {df_target['scenario'].unique()}):")
print(f"Per-capita CO2 > 10:  {count_gt_10}")
print(f"Per-capita CO2 > 100: {count_gt_100}")
print(f"Per-capita CO2 < 0:   {count_lt_0}")
print("-" * 30)

total_count = len(df_target)
print(f"Share > 10: {count_gt_10 / total_count:.2%}")