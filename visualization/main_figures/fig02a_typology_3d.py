# -*- coding: utf-8 -*-
"""
3D 散点绘图脚本（读取聚类 CSV 并绘图，三轴使用“有符号对数”坐标，刻度显示原值）
输入 CSV 至少包含：UID, ua_growth, light_growth, height_std_2015, cluster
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

# ======= 参数（自行修改）=======
IN_CSV  = r"output/v18/cluster_for_plot_v18.csv"
OUT_PNG = r"output/v18/cluster_3d.png"
OUT_COLOR_CSV = r"output/v18/cluster_color_map.csv"

# 轴刻度（用“原值”指定，脚本会自动映射到 slog 位置）
xticks_raw = [0, 10]
yticks_raw = [-10, 0, 10]
zticks_raw = [0, 10, 100]

# 可选：原值空间的显示范围（不想限制可设为 None）
LIMS_RAW = dict(
    x=(-5, 20),
    y=(-10, 60),
    z=(-0.5, 500),
)

# ======= 工具 =======
def slog(x):
    x = np.asarray(x, float)
    return np.sign(x) * np.log10(np.abs(x) + 1.0)

def slog_inv(y):
    y = np.asarray(y, float)
    return np.sign(y) * (10.0 ** np.abs(y) - 1.0)

def set_custom_ticks(ax, xticks_raw=None, yticks_raw=None, zticks_raw=None, fmt='g'):
    """手动指定刻度（原值）。会映射到 slog 空间并设置标签。"""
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

# ======= 读数据 =======
df = pd.read_csv(IN_CSV, low_memory=False)
need = ['UID', 'ua_growth', 'light_growth', 'height_std_2015', 'cluster']
miss = [c for c in need if c not in df.columns]

df = df.dropna(subset=['ua_growth', 'light_growth', 'height_std_2015'])

X_raw = df[['ua_growth','light_growth','height_std_2015']].to_numpy(float)
x, y, z = slog(X_raw[:,0]), slog(X_raw[:,1]), slog(X_raw[:,2])

labels = df['cluster'].to_numpy(int)
clusters = np.unique(labels)

# ======= 绘图 =======
fig = plt.figure(figsize=(6.5, 6.5), dpi=160)
ax = fig.add_subplot(111, projection='3d')

_vir = _cmaps.get_cmap('Set2')
colors = [_vir(i / max(len(clusters)-1, 1)) for i in range(len(clusters))]

for i, c in enumerate(clusters):
    m = (labels == c)
    ax.scatter(x[m], y[m], z[m], s=20,
               edgecolor='black', linewidths=0.8, alpha=0.5,
               color=colors[i], label=f'Cluster {c}')

# 轴范围：强制包含 0（原点）
for arr, setter in [(x, ax.set_xlim), (y, ax.set_ylim), (z, ax.set_zlim)]:
    lo, hi = float(np.nanmin(arr)), float(np.nanmax(arr))
    lo = min(lo, 0.0); hi = max(hi, 0.0)
    setter(lo, hi)

# 自定义刻度（显示原值标签）
set_custom_ticks(ax, 
                 xticks_raw, 
                 yticks_raw, 
                 zticks_raw, fmt='g')

# 去掉网格和背景面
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

# 去掉“刻度小竖线”（仅保留文字）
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

# 轴标签 & 视角
ax.set_xlabel('Built-up area expansion (km$^2$)', labelpad=-4)
ax.set_ylabel('Light intesity growth', labelpad=-6)
ax.set_zlabel('Urban height deviation (m)',        labelpad=-7)
ax.set_box_aspect((1,1,1))
ax.zaxis._axinfo['juggled'] = (1, 2, 0)
ax.view_init(elev=22, azim=35)

# 原值范围（可选）
lim_raw(ax, **LIMS_RAW)

# 图例可按需打开
#ax.legend(frameon=False, fontsize=8, loc='upper right')

plt.subplots_adjust(left=0.01, right=0.985, top=0.985, bottom=0.05)
os.makedirs(os.path.dirname(OUT_PNG), exist_ok=True)
plt.savefig(OUT_PNG, dpi=300)
plt.show()
print(f"[OK] 保存: {OUT_PNG}")
