# -*- coding: utf-8 -*-
"""
100% stacked horizontal bars (country x cluster),
with the number of cities per country on a separate right-hand axis
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib import colormaps as _cmaps
from matplotlib.ticker import MaxNLocator

# Style
plt.rcParams.update({
    'font.family': 'Arial',
    'axes.labelsize': 14,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
})

# ===== Paths and columns =====
csv = r"data/merged_annex1_v9_sspco2_units_cluster.csv"
COUNTRY_COL = "GID_0"
CLUSTER_COL = "cluster"
UID_COL = "UID"  

# ===== Load =====
df = pd.read_csv(csv, usecols=[COUNTRY_COL, CLUSTER_COL, UID_COL])

# Counts by (country, cluster)
tab = (
    df.assign(_w=1)
      .pivot_table(index=COUNTRY_COL, columns=CLUSTER_COL, values="_w", aggfunc="sum", fill_value=0)
)

# Row-normalize to shares
share = tab.div(tab.sum(axis=1), axis=0).fillna(0)

labels = df['cluster'].to_numpy(int)
clusters = np.unique(labels)

# Sort by cluster-0 share, else by total count
if 0 in share.columns:
    order = share.sort_values(by=0, ascending=False).index
else:
    order = tab.sum(axis=1).sort_values(ascending=False).index
share = share.loc[order]
tab = tab.loc[order]

# Clusters in ascending order
share = share.reindex(sorted(share.columns), axis=1)

# ===== City counts per country =====
uid_counts = (df.dropna(subset=[UID_COL]).groupby(COUNTRY_COL)[UID_COL].nunique())
n_per_country = uid_counts.reindex(share.index).fillna(0).astype(int)
y_labels = [f"{c}" for c in share.index]

# ===== Colors =====
_vir = _cmaps.get_cmap('Set2')
colors = [_vir(i / max(len(clusters)-1, 1)) for i in range(len(clusters))]

# ===== Plot =====
fig_h = max(6, 0.28 * len(share))
fig, ax = plt.subplots(figsize=(4, fig_h), dpi=200)

left = np.zeros(len(share))
y = np.arange(len(share))
for i, c in enumerate(share.columns):
    ax.barh(y, share[c].to_numpy(), left=left, label=f"{c}", color=colors[i], 
            edgecolor='black', linewidth=0.5)
    left += share[c].to_numpy()

ax.set_xlim(0, 1)
ax.set_xlabel("Share of cities (by cluster)")
ax.xaxis.set_major_locator(MaxNLocator(nbins=2))
ax.set_yticks(y)
ax.set_yticklabels(y_labels)
ax.set_ylim(-0.5, len(share) - 0.5)
plt.legend()
ax.invert_yaxis()

# ===== Right axis: city counts =====
uid_per_country = n_per_country.to_numpy()
uid_sm = pd.Series(uid_per_country).rolling(window=5, center=True, min_periods=1).mean().to_numpy()

divider = make_axes_locatable(ax)
axr = divider.append_axes("right", size="25%", pad=0.25, sharey=ax)
axr.set_xlim(0, (uid_per_country.max() * 1.15) if len(uid_per_country) else 1)
axr.set_xlabel("Cities", labelpad=6)
axr.grid(axis='x', linestyle='--')
axr.tick_params(axis="y", left=False, labelleft=False)
axr.patch.set_alpha(0)
axr.plot(uid_sm, y, linewidth=1, zorder=3, color='black')

# Keep only the bottom spine
for a in (ax, axr):
    a.spines['top'].set_visible(False)
    a.spines['right'].set_visible(False)
    a.spines['left'].set_visible(False)
    a.spines['bottom'].set_visible(True)
    a.tick_params(axis='x', top=False, bottom=True)
    a.tick_params(axis='both', which='both', length=0)

plt.tight_layout(pad=0.2)
plt.show()
