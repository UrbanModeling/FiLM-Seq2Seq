# -*- coding: utf-8 -*-
"""
3D scatter of city typologies (signed-log axes, ticks labelled in raw values)
Input CSV columns: UID, ua_growth, light_growth, height_std_2015, cluster
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import colormaps as _cmaps

plt.rcParams['font.family'] = 'Arial'
plt.rcParams['axes.labelsize'] = 9.5
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9

# ======= Parameters =======
IN_CSV  = r"output/v18/cluster_for_plot_v18.csv"
OUT_PNG = r"output/v18/cluster_3d.png"
OUT_COLOR_CSV = r"output/v18/cluster_color_map.csv"

# Axis ticks in raw values (mapped to slog)
xticks_raw = [0, 10]
yticks_raw = [-10, 0, 10]
zticks_raw = [0, 10, 100]

# Optional raw-value axis limits (None = auto)
LIMS_RAW = dict(
    x=(-5, 20),
    y=(-10, 60),
    z=(-0.5, 500),
)

# ======= Helpers =======
def slog(x):
    x = np.asarray(x, float)
    return np.sign(x) * np.log10(np.abs(x) + 1.0)

def slog_inv(y):
    y = np.asarray(y, float)
    return np.sign(y) * (10.0 ** np.abs(y) - 1.0)

def set_custom_ticks(ax, xticks_raw=None, yticks_raw=None, zticks_raw=None, fmt='g'):
    """Set ticks given in raw values, mapped to slog space."""
    def _apply(set_ticks, set_ticklabels, vals_raw):
        if vals_raw is None:
            return
        vals_raw = np.asarray(list(vals_raw), float)
        pos = slog(vals_raw)
        set_ticks(pos)
        set_ticklabels([format(v, fmt) for v in vals_raw])

    _apply(ax.set_xticks, ax.set_xticklabels, xticks_raw)
    _apply(ax.set_yticks, ax.set_yticklabels, yticks_raw)
    _apply(ax.set_zticks, ax.set_zticklabels, zticks_raw)

def lim_raw(ax, x=None, y=None, z=None):
    s = lambda a: tuple(np.sign(a) * np.log10(np.abs(a) + 1.0))
    if x is not None: ax.set_xlim(*s(np.array(x, float)))
    if y is not None: ax.set_ylim(*s(np.array(y, float)))
    if z is not None: ax.set_zlim(*s(np.array(z, float)))

# ======= Load =======
df = pd.read_csv(IN_CSV, low_memory=False)
need = ['UID', 'ua_growth', 'light_growth', 'height_std_2015', 'cluster']
miss = [c for c in need if c not in df.columns]

df = df.dropna(subset=['ua_growth', 'light_growth', 'height_std_2015'])

X_raw = df[['ua_growth','light_growth','height_std_2015']].to_numpy(float)
x, y, z = slog(X_raw[:,0]), slog(X_raw[:,1]), slog(X_raw[:,2])

labels = df['cluster'].to_numpy(int)
clusters = np.unique(labels)

# ======= Plot =======
fig = plt.figure(figsize=(6.5, 6.5), dpi=160)
ax = fig.add_subplot(111, projection='3d')

_vir = _cmaps.get_cmap('Set2')
colors = [_vir(i / max(len(clusters)-1, 1)) for i in range(len(clusters))]

for i, c in enumerate(clusters):
    m = (labels == c)
    ax.scatter(x[m], y[m], z[m], s=20,
               edgecolor='black', linewidths=0.8, alpha=0.5,
               color=colors[i], label=f'Cluster {c}')

# Axis limits include the origin
for arr, setter in [(x, ax.set_xlim), (y, ax.set_ylim), (z, ax.set_zlim)]:
    lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
    lo = min(lo, 0.0); hi = max(hi, 0.0)
    setter(lo, hi)

# Ticks with raw-value labels
set_custom_ticks(ax, 
                 xticks_raw, 
                 yticks_raw, 
                 zticks_raw, fmt='g')

# Remove grid and panes
ax.grid(False)
for a in (ax.xaxis, ax.yaxis, ax.zaxis):
    try:
        a._axinfo["grid"]["linewidth"] = 0.0
    except Exception:
        pass
for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
    try:
        pane.set_visible(False)
    except Exception:
        pass

# Hide tick marks, keep labels
ax.tick_params(axis='x', which='both', pad=-3, length=0, width=0)
ax.tick_params(axis='y', which='both', pad=-4, length=0, width=0)
ax.tick_params(axis='z', which='both', pad=-3, length=0, width=0)
for a in (ax.xaxis, ax.yaxis, ax.zaxis):
    try:
        info = a._axinfo
        info['tick']['inward_factor'] = 0.0
        info['tick']['outward_factor'] = 0.0
        info['tick']['linewidth'] = [0.0, 0.0]
        info['tick']['size'] = [0.0, 0.0]
    except Exception:
        pass

# Labels and view angle
ax.set_xlabel('Built-up area expansion (km$^2$)', labelpad=-4)
ax.set_ylabel('Light intesity growth', labelpad=-6)
ax.set_zlabel('Urban height deviation (m)',        labelpad=-7)
ax.set_box_aspect((1,1,1))
ax.zaxis._axinfo['juggled'] = (1, 2, 0)
ax.view_init(elev=22, azim=35)

# Raw-value limits (optional)
lim_raw(ax, **LIMS_RAW)

# Legend (optional)
#ax.legend(frameon=False, fontsize=8, loc='upper right')

plt.subplots_adjust(left=0.01, right=0.985, top=0.985, bottom=0.05)
os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
plt.savefig(OUT_PNG, dpi=300)
plt.show()
print(f"[OK] Saved: {OUT_PNG}")
