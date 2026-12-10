# -*- coding: utf-8 -*-
"""
Created on Tue Oct 28 22:33:09 2025
"""

# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import colors

# Inputs (left/right panels)
CSV_LEFT  = r"output/v17_fi_ablation/summary/all_ablation_feature_v17.csv"
CSV_RIGHT = r"output/v17_fi_permimp/summary/all_permimp_feature_v17.csv"

# Tunables (shared)
PCTL_FOR_ABSMAX = 100
LINTHRESH_SCALE = 0.25
TYPICAL_PCTL    = 60
CMAP_NAME       = 'RdBu'

# Font sizes
BASE_FONTSIZE   = 9
LABEL_FONTSIZE  = 9
TICK_FONTSIZE   = 9

plt.rcParams.update({
    'font.size': BASE_FONTSIZE,
    'axes.labelsize': LABEL_FONTSIZE,
    'axes.titlesize': LABEL_FONTSIZE,
    'xtick.labelsize': TICK_FONTSIZE,
    'ytick.labelsize': TICK_FONTSIZE,
})

cmap = plt.colormaps.get(CMAP_NAME)

def plot_panel(ax, csv_path, xlabel):
    df = pd.read_csv(csv_path)

    xs_all = df['rel_increase_mean'].to_numpy(dtype=float)
    m = np.isfinite(xs_all)
    df = df.loc[m].copy()
    xs = df['rel_increase_mean'].to_numpy(dtype=float)

    # Sort and y positions
    order = (df.groupby('feature')['rel_increase_mean']
               .mean().sort_values(ascending=False).index.tolist())
    ypos  = {feat: i for i, feat in enumerate(order)}
    ys    = df['feature'].map(ypos).to_numpy(dtype=float)

    # y jitter
    rng = np.random.default_rng(0)
    yj  = ys + rng.normal(0.0, 0.09, size=len(ys))

    # Log threshold and color norm
    absxs = np.abs(xs[np.isfinite(xs)])
    if absxs.size == 0:
        ax.axis('off'); return

    absmax = float(np.percentile(absxs, PCTL_FOR_ABSMAX))
    absmax = max(absmax, 1e-12)
    typical   = float(np.percentile(absxs, TYPICAL_PCTL))
    linthresh = typical * LINTHRESH_SCALE
    if linthresh <= 0 or not np.isfinite(linthresh):
        linthresh = absmax * 0.02

    norm = colors.SymLogNorm(linthresh=linthresh, vmin=-absmax, vmax=absmax, base=10)

    # Plot
    sc = ax.scatter(xs, yj, c=xs, cmap=cmap, norm=norm,
                    s=15, alpha=1, edgecolors='white', lw=0.3)
    ax.axvline(0, lw=0.7, ls='-', color='grey', alpha=0.6)

    # Axes and grid
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, rotation=0)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)

    ax.xaxis.grid(False)
    ax.grid(True, axis='y', linestyle='--', linewidth=0.7, alpha=0.6)

    for spine in ['left', 'top', 'right']:
        ax.spines[spine].set_visible(False)

    # Colorbar on the right of each panel
    cbar = ax.figure.colorbar(
        sc, ax=ax, orientation='vertical',
        fraction=0.025, pad=0.06, aspect=30
    )
    cbar.set_ticks([]); cbar.ax.minorticks_off()
    cbar.ax.tick_params(length=0)
    cbar.outline.set_visible(False)
    cbar.set_ticks([-absmax, absmax])
    cbar.set_ticklabels(['low', 'high'])

# Two panels in one row
fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.6), dpi=200)
axL, axR = axes

plot_panel(axL, CSV_LEFT,  xlabel='ablation_increase')
plot_panel(axR, CSV_RIGHT, xlabel='permimp_increase')

# Horizontal spacing
fig.subplots_adjust(wspace=0.35)
fig.tight_layout()
plt.show()
