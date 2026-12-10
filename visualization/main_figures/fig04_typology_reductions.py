# -*- coding: utf-8 -*-
"""
Created on Thu Nov 27 23:45:29 2025
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

# ==========================================
# 0. Style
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
file_path = r"output/v19_final/results/m95v19_gp.csv"
df = pd.read_csv(file_path)

# Filters
target_scenarios = ['SSP1', 'BAU', 'SSP5'] 
target_years = [2021, 2050]

# 1.1 Target scenarios and years
df_filtered = df[
    (df['scenario'].isin(target_scenarios)) & 
    (df['year'].isin(target_years))
].copy()

# 1.2 Per-capita emissions
df_filtered = df_filtered[df_filtered['pop'] > 0]
df_filtered['per_capita_co2'] = df_filtered['co2_mu'] / df_filtered['pop']

# 1.3 Pivot 2021 and 2050 to columns (UID = city ID)
pivot_df = df_filtered.pivot_table(
    index=['UID', 'cluster', 'scenario'], 
    columns='year', 
    values='per_capita_co2',
    aggfunc='first'
).dropna()

# 1.4 Per-capita reduction (2021 - 2050)
pivot_df['reduction'] = pivot_df[2021] - pivot_df[2050]

plot_df = pivot_df.reset_index()


# ==========================================
# 2. Prepare data
# ==========================================
clusters = sorted(plot_df['cluster'].unique())
x_base = np.arange(len(clusters))


# Box positions
box_width = 0.1
offsets = [-0.25, 0, 0.25] 

# Colors
colors = {
    'SSP1': '#2C3E50',
    'BAU':  '#F39C12',
    'SSP5': '#C0392B'
}

# ==========================================
# 3. Plot
# ==========================================
fig, ax = plt.subplots(figsize=(5, 3.5))

legend_handles = []

for i, scen in enumerate(target_scenarios):
    # 3.1 Data
    data_to_plot = []
    # Medians for the markers
    medians = [] 
    
    for c in clusters:
        # Reductions for this cluster and scenario
        subset = plot_df[(plot_df['cluster'] == c) & (plot_df['scenario'] == scen)]
        vals = subset['reduction'].values
        
        if len(vals) > 0:
            data_to_plot.append(vals)
            medians.append(np.median(vals))
        else:
            data_to_plot.append([])
            medians.append(np.nan)
    
    # 3.2 Positions
    positions = x_base + offsets[i]
    color = colors[scen]
    
    # 3.3 Box plot without caps and fliers
    bp = ax.boxplot(
        data_to_plot,
        positions=positions,
        widths=box_width,
        whis=(10, 90),
        patch_artist=True,
        showcaps=False,
        showfliers=False,
        medianprops={'visible': False},  # hide default median line
        whiskerprops={'linewidth': 1.5, 'color': color}
    )
    
    # 3.4 Box colors
    for patch in bp['boxes']:
        patch.set_facecolor(color)
        patch.set_edgecolor(color)
        patch.set_alpha(0.9)
    
    # 3.5 Median markers
    ax.scatter(
        positions, 
        medians, 
        color='#FFFF00',
        s=20,
        zorder=5, 
        edgecolor='none',
        label=scen if i == 0 else ""
    )
    
    # Legend handles
    from matplotlib.patches import Patch
    legend_handles.append(Patch(facecolor=color, edgecolor='none', label=scen))

# ==========================================
# 4. Labels
# ==========================================
ax.set_xticks(x_base)
# Cluster names, rotated
ax.set_xticklabels([CLUSTER_NAMES.get(c, str(c)) for c in clusters], rotation=-15, ha='center')

# Let matplotlib set the y range
ax.set_ylim(bottom=-5.9, top=17.9)

ax.set_ylabel('Per Capita CO2 Reduction (t)')
ax.set_title('Per Capita CO2 Reduction, 2021-2050', fontsize=11)

ax.yaxis.set_major_locator(MaxNLocator(nbins=4))

# Legend
ax.legend(handles=legend_handles, frameon=False, loc='upper right')

# Grid and spines
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
for spine in ax.spines.values():
    spine.set_edgecolor('black')

plt.tight_layout()
plt.show()