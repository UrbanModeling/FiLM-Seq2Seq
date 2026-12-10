# -*- coding: utf-8 -*-
"""
横向 100% 归一化堆叠条形图（国家×聚类）
右侧显示“唯一 UID 数量”的平滑折线与数值（独立右侧轴，不与柱图重叠）
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable  # 右侧追加坐标轴
from matplotlib import colormaps as _cmaps
from matplotlib.ticker import MaxNLocator

# —— 显示样式 ——
plt.rcParams.update({
    'font.family': 'Arial',
    'axes.labelsize': 14,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
})

# ===== 路径与列名 =====
csv = r"data/merged_annex1_v9_sspco2_units_cluster.csv"
COUNTRY_COL = "GID_0"
CLUSTER_COL = "cluster"
UID_COL = "UID"  

# ===== 读取 & 预处理 =====
df = pd.read_csv(csv, usecols=[COUNTRY_COL, CLUSTER_COL, UID_COL])

# （国家, 聚类）计数表（用于占比）
tab = (
    df.assign(_w=1)
      .pivot_table(index=COUNTRY_COL, columns=CLUSTER_COL, values="_w", aggfunc="sum", fill_value=0)
)

# 行归一化 → 占比
share = tab.div(tab.sum(axis=1), axis=0).fillna(0)

labels = df['cluster'].to_numpy(int)
clusters = np.unique(labels)

# 排序：优先按簇0占比降序；若无簇0，则按总样本数降序
if 0 in share.columns:
    order = share.sort_values(by=0, ascending=False).index
else:
    order = tab.sum(axis=1).sort_values(ascending=False).index
share = share.loc[order]
tab = tab.loc[order]  # 与 share 对齐

# 列（簇）从小到大排序
share = share.reindex(sorted(share.columns), axis=1)

# ===== y 轴标签用“不重复 UID 数量” =====
uid_counts = (df.dropna(subset=[UID_COL]).groupby(COUNTRY_COL)[UID_COL].nunique())
n_per_country = uid_counts.reindex(share.index).fillna(0).astype(int)
y_labels = [f"{c}" for c in share.index]

# ===== 颜色（整体压暗一点）=====
_vir = _cmaps.get_cmap('Set2')
colors = [_vir(i / max(len(clusters)-1, 1)) for i in range(len(clusters))]

# ===== 绘图（横向 100% 堆叠）=====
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
ax.set_ylim(-0.5, len(share) - 0.5)  # 紧贴首尾
plt.legend()
ax.invert_yaxis()

# ===== 右侧：唯一 UID 数量（平滑折线 + 数值，独立轴）=====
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

# 仅保留底部框线（主图 ax 与右侧面板 axr）
for a in (ax, axr):
    a.spines['top'].set_visible(False)
    a.spines['right'].set_visible(False)
    a.spines['left'].set_visible(False)
    a.spines['bottom'].set_visible(True)   # 只留底部
    a.tick_params(axis='x', top=False, bottom=True)
    a.tick_params(axis='both', which='both', length=0)   # 不画小竖线

plt.tight_layout(pad=0.2)
plt.show()
