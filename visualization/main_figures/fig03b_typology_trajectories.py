# -*- coding: utf-8 -*-
"""
Modified on Tue Nov 25 2025
"""

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import math

# Style
plt.rcParams.update({
    'font.family': 'Arial',
    'axes.labelsize': 9,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
})

# Colors
SCEN_COLORS = {
    "SSP5":  "#9e3d3d",
    "BAU":   "#3b6a8f",
    "SSP1":  "#5b8c4d",
}
HIST_COLOR = "#4d4d4d"

# Paths and parameters
HIST_CSV_PATH = r"data/merged_annex1_v9_sspco2_units_cluster.csv"
CSV_PATH      = r"output/v18_co2mc_v4/city/annexI_cities_scen_v17_mc_stats_cluster.csv"

HIST_YEAR_START, HIST_YEAR_END = 2001, 2020
TAR_HIST  = 'co2'
TAR_PRED  = 'co2_mu'
SELECTED_COUNTRY = None
SCENARIOS = ['BAU', 'SSP1', 'SSP5']

# Load
df_pred = pd.read_csv(CSV_PATH)
df_hist = pd.read_csv(HIST_CSV_PATH)

# Optional country filter
if SELECTED_COUNTRY:
    if 'GID_0' in df_pred.columns:
        df_pred = df_pred[df_pred['GID_0'] == SELECTED_COUNTRY]
    if 'GID_0' in df_hist.columns:
        df_hist = df_hist[df_hist['GID_0'] == SELECTED_COUNTRY]
country_name = SELECTED_COUNTRY or "All Countries"

# Filter years and scenarios
if 'year' in df_hist.columns:
    df_hist = df_hist[(df_hist['year'] >= HIST_YEAR_START) & (df_hist['year'] <= HIST_YEAR_END)]
if 'scenario' in df_pred.columns:
    df_pred = df_pred[df_pred['scenario'].isin(SCENARIOS)]

# Subplot grid
CLUSTERS = [0, 1, 2, 3, 4]

# Cluster names
CLUSTER_NAMES = {
    0: "Intense vertical",
    1: "Stable",
    2: "Highly growing",
    3: "Sprawling",
    4: "Moderate vertical"
}

cols = 1
rows = math.ceil(len(CLUSTERS) / cols)

fig, axes = plt.subplots(rows, cols, figsize=(4, 8), sharex=True, sharey=False)
axes = axes.flatten()

for ax, c in zip(axes, CLUSTERS):
    # Data for this cluster
    pred_c = df_pred[df_pred.get('cluster', -1) == c]
    hist_c = df_hist[df_hist.get('cluster', -1) == c]

    # Projections
    if {'year', 'scenario', TAR_PRED}.issubset(pred_c.columns):
        for scen, g in pred_c.groupby('scenario'):
            # Aggregate mean and bounds
            agg_cols = [TAR_PRED]
            if 'co2_q05' in g.columns: agg_cols.append('co2_q05')
            if 'co2_q95' in g.columns: agg_cols.append('co2_q95')
            
            nat = g.groupby('year', as_index=False)[agg_cols].sum()
            
            color = SCEN_COLORS.get(scen, None)
            
            line, = ax.plot(
                nat['year'], nat[TAR_PRED], 
                label=scen, 
                linewidth=1, 
                linestyle=(0, (7, 5)),
                color=color
            )
            
            # Uncertainty band
            if 'co2_q05' in nat.columns and 'co2_q95' in nat.columns:
                ax.fill_between(
                    nat['year'], 
                    nat['co2_q05'], 
                    nat['co2_q95'], 
                    color=line.get_color(), 
                    alpha=0.7,
                    linewidth=0
                )

    # History
    if {'year', TAR_HIST}.issubset(hist_c.columns):
        nat_h = hist_c.groupby('year', as_index=False)[TAR_HIST].sum()
        ax.plot(
            nat_h['year'], nat_h[TAR_HIST], 
            label='History', 
            color=HIST_COLOR,
            linewidth=1
        )

    # Divider and title
    ax.axvline(HIST_YEAR_END + 0.5, ls='--', lw=0.8, color='gray', alpha=0.9)
    
    cluster_name = CLUSTER_NAMES.get(c, f"Cluster {c}")
    ax.text(0.95, 0.98, cluster_name, transform=ax.transAxes, ha="right", va="top", fontsize=10)

    # Independent y axes
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    sci = ScalarFormatter(useMathText=True); sci.set_scientific(True); sci.set_powerlimits((0, 0))
    ax.yaxis.set_major_formatter(sci)

    ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.5)
    for s in ax.spines.values():
        s.set_visible(True); s.set_color('black'); s.set_linewidth(0.5)

# Hide unused subplots
for ax in axes[len(CLUSTERS):]:
    ax.axis('off')

# Shared ticks and labels
for ax in axes:
    ax.set_xticks([2001, 2020, 2036, 2050])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=2, integer=True))
    y0, y1 = ax.get_ylim()
    ax.set_ylim(y0, y1 + (y1 - y0) * 0.15)  # 15% headroom
    
fig.supxlabel("")
fig.supylabel("Total CO2 Emissions", fontsize=9)

plt.tight_layout(rect=[-0.04, 0, 1, 0.98])
plt.show()
