# -*- coding: utf-8 -*-
"""
Created on Thu Nov 27 23:17:38 2025
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['xtick.labelsize'] = 11
plt.rcParams['ytick.labelsize'] = 11

# ================= Cluster names =================
CLUSTER_NAMES = {
    0: "Intense vertical",
    1: "Stable",
    2: "Highly growing",
    3: "Sprawling",
    4: "Moderate vertical"
}

# 1. Load
file_path = r"output/v19_final/results/m95v19_gp.csv"
df = pd.read_csv(file_path)

# 2. Filter
# 2050 only
df_2050 = df[df['year'] == 2050].copy()

# ---------------------------------------------------------
# 3. Aggregate
# ---------------------------------------------------------

# A. Totals and bounds by scenario
# Assumes q05/q95 are additive
df_total = df_2050.groupby('scenario')[['co2_mu', 'co2_q05', 'co2_q95']].sum()

# Sort by total
df_total = df_total.sort_values(by='co2_mu', ascending=True)

sorted_scenarios = df_total.index 

# B. Stacked bar heights
df_stack = df_2050.groupby(['scenario', 'cluster'])['co2_mu'].sum().reset_index()

# Cluster numbers -> names
df_stack['cluster'] = df_stack['cluster'].map(CLUSTER_NAMES).fillna(df_stack['cluster'])

df_pivot = df_stack.pivot(index='scenario', columns='cluster', values='co2_mu')

# Follow the scenario order
df_pivot = df_pivot.reindex(sorted_scenarios)

# Fix the cluster order so colors stay consistent
ordered_cols = [CLUSTER_NAMES[i] for i in range(5) if CLUSTER_NAMES[i] in df_pivot.columns]
df_pivot = df_pivot[ordered_cols]

# C. Relative error
y_err_lower = df_total['co2_mu'] - df_total['co2_q05']
y_err_upper = df_total['co2_q95'] - df_total['co2_mu']
yerr = [y_err_lower, y_err_upper]

# ---------------------------------------------------------
# 4. Plot
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(5, 3.5))

# Colors (one per cluster)
colors = ['#BFEFFF', '#F5C75D', '#D95319', '#54270F', '#8B0000']

# Stacked bars
df_pivot.plot(kind='bar', stacked=True, ax=ax, color=colors[:len(df_pivot.columns)], 
              width=0.8, edgecolor='none', zorder=2)

# 5. Styling
ax.set_xlabel('')
ax.set_ylabel('Urban CO$_2$ emissons (t)')
ax.set_title('Total Emissions, 2050', fontsize=11) 

# Hide top/right spines
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(1)
ax.spines['bottom'].set_linewidth(1)

ax.yaxis.set_major_locator(MaxNLocator(nbins=4))

# X tick labels
plt.xticks(rotation=0)
plt.ylim(0, 2e10)

# Legend in stacking order
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles[::-1], labels[::-1], 
          frameon=False, 
          loc='upper left',
          ncol=2,
          fontsize=11)

plt.tight_layout()
plt.show()