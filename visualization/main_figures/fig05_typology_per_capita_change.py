# -*- coding: utf-8 -*-
"""
Created on Sat Nov 29 15:51:33 2025
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

# ==========================================
# 0. Style and names
# ==========================================
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['xtick.labelsize'] = 11
plt.rcParams['ytick.labelsize'] = 11

# Cluster names
CLUSTER_NAMES = {
    0: "Intense vertical",
    1: "Stable",
    2: "Highly growing",
    3: "Sprawling",
    4: "Moderate vertical"
}

# ==========================================
# 1. Load and process
# ==========================================
pred_path = r"output/v18/results/results_m95v19.csv"
hist_path = r"data/merged_annex1_v9.5.csv"

# 1.1 Historical reduction (2001-2020)
df_hist = pd.read_csv(hist_path)
df_hist = df_hist[df_hist['year'].isin([2001, 2020])].copy()
# Totals
df_hist_agg = df_hist.groupby(['cluster', 'year'])['co2'].sum().unstack(level='year')

if 2001 in df_hist_agg.columns and 2020 in df_hist_agg.columns:
    df_hist_agg['reduction'] = df_hist_agg[2001] - df_hist_agg[2020]
else:
    df_hist_agg['reduction'] = 0
df_hist_final = df_hist_agg[['reduction']].reset_index()

# 1.2 Scenario reduction (2021-2050)
df_pred = pd.read_csv(pred_path)
target_scenarios = ['BAU', 'SSP1', 'SSP5']
df_pred = df_pred[
    (df_pred['scenario'].isin(target_scenarios)) & 
    (df_pred['year'].isin([2021, 2050]))
].copy()

cols_to_sum = ['co2_mu', 'co2_q05', 'co2_q95']
df_pred_agg = df_pred.groupby(['cluster', 'scenario', 'year'])[cols_to_sum].sum().reset_index()

df_pivot = df_pred_agg.pivot_table(
    index=['cluster', 'scenario'], 
    columns='year', 
    values=cols_to_sum
)
df_pivot.columns = [f'{col}_{year}' for col, year in df_pivot.columns]
df_pivot = df_pivot.reset_index()

# Metrics
df_pivot['reduction_mu'] = df_pivot['co2_mu_2021'] - df_pivot['co2_mu_2050']
# Max reduction = 2021 mean - 2050 q05
df_pivot['reduction_max'] = df_pivot['co2_mu_2021'] - df_pivot['co2_q05_2050']
# Min reduction = 2021 mean - 2050 q95
df_pivot['reduction_min'] = df_pivot['co2_mu_2021'] - df_pivot['co2_q95_2050']

# ==========================================
# 2. Prepare
# ==========================================
clusters = sorted(list(set(df_pivot['cluster'].unique()) | set(df_hist_final['cluster'].unique())))
y_base = np.arange(len(clusters))

# ==========================================
# 3. Plot
# ==========================================
# Height scales with the number of clusters
fig, ax = plt.subplots(figsize=(5, 3.5))

# 3.1 History (grey bars)
bar_height = 0.9
hist_vals = [df_hist_final.set_index('cluster')['reduction'].get(c, 0) for c in clusters]

ax.barh(
    y_base, 
    hist_vals, 
    height=bar_height, 
    color='white', 
    edgecolor='black',
    lw=1.2,
    label='History',
    alpha=0.5,
    zorder=1
)

# 3.2 Projections (bars and mean markers)
# Colors
colors = {
    'SSP5': '#C0392B',
    'BAU':  '#E67E22',
    'SSP1': '#2C3E50'
}
# Vertical offsets: SSP5 top, BAU middle, SSP1 bottom
offsets = {'SSP5': 0.15, 'BAU': 0.0, 'SSP1': -0.15}

# Legend order
scenarios_ordered = ['SSP5', 'BAU', 'SSP1']

for scen in scenarios_ordered:
    subset = df_pivot[df_pivot['scenario'] == scen].set_index('cluster')
    
    y_vals = [subset.loc[c, 'reduction_mu'] if c in subset.index else np.nan for c in clusters]
    y_max = [subset.loc[c, 'reduction_max'] if c in subset.index else np.nan for c in clusters]
    y_min = [subset.loc[c, 'reduction_min'] if c in subset.index else np.nan for c in clusters]
    
    # Error extents
    xerr_left = np.array(y_vals) - np.array(y_min)
    xerr_right = np.array(y_max) - np.array(y_vals)
    xerr = [xerr_left, xerr_right]
    
    # 1. Range as thick error bars
    ax.errorbar(
        x=y_vals,
        y=y_base + offsets[scen],
        xerr=xerr,
        fmt='none',
        ecolor=colors[scen],
        elinewidth=2.2,
        capsize=0,
        label=scen,
        zorder=2,
        alpha=0.9
    )
    
    # 2. Mean markers
    ax.scatter(
        y_vals,
        y_base + offsets[scen],
        color=colors[scen],  
        s=33,
        zorder=3,
        edgecolor='none'
    )

# ==========================================
# 4. Labels
# ==========================================
ax.set_yticks(y_base)
# Cluster names
ax.set_yticklabels([CLUSTER_NAMES.get(c, str(c)) for c in clusters])

ax.set_xlabel('Total Emission Reduction (t)')
ax.set_title('Emission Reduction: 2001-2020 & 2021-2050', fontsize=11.5)

ax.xaxis.set_major_locator(MaxNLocator(nbins=4))

# X grid
ax.axvline(0, color='black', linewidth=0.8, linestyle='-')

# Hide extra spines
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_visible(False)

# Legend
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles, labels, loc='lower right', frameon=False, fontsize=10)

plt.tight_layout()
plt.show()