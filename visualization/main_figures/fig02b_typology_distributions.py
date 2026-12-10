# -*- coding: utf-8 -*-
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import colors as mcolors
from matplotlib.ticker import MaxNLocator

plt.rcParams['font.family'] = 'Arial'
plt.rcParams['axes.labelsize'] = 10
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10

# ===== Paths =====
IN_CSV = r"output/v18/cluster_for_plot_v18.csv"

# ===== Load =====
df = pd.read_csv(IN_CSV, usecols=['cluster', 'ua_growth', 'light_growth', 'height_std_2015']).dropna()
df['cluster'] = df['cluster'].astype(int)
clusters = np.sort(df['cluster'].unique())

def data_by_cluster(col):
    return [df.loc[df['cluster'] == c, col].to_numpy(float) for c in clusters]

# Colors (Set2)
cmap = plt.get_cmap('Set2')
colors = [cmap(i / max(len(clusters) - 1, 1)) for i in range(len(clusters))]

# ===== Three box plots in one row =====
fig, axes = plt.subplots(1, 3, figsize=(7, 3), dpi=160)

for ax, (col, lab) in zip(
    axes,
    [
        ('ua_growth', 'Built-up area expansion (km$^2$)'),
        ('light_growth', 'Light intensity growth'),
        ('height_std_2015', 'Urban height deviation (m)'),
    ],
):
    bp = ax.boxplot(
        data_by_cluster(col),
        patch_artist=True,
        showfliers=False,
        widths=0.6,
    )
    for patch, c in zip(bp['boxes'], colors):
        patch.set_facecolor(mcolors.to_rgba(c, alpha=0.8))
        patch.set_edgecolor('black')

    ax.set_xticks(range(1, len(clusters) + 1), [str(c) for c in clusters])
    ax.set_xlabel('Type')
    ax.set_ylabel(lab)
    ax.yaxis.grid(True, ls='--', alpha=0.5)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)

fig.tight_layout()
plt.show()
