# -*- coding: utf-8 -*-
"""
Created on Tue Nov 11 22:38:55 2025
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'Arial'
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['xtick.labelsize'] = 14
plt.rcParams['ytick.labelsize'] = 14

# ===== 路径 =====
csv_path = r"output/v18/time_series/by_country_BAU.csv"

# ===== 读取并统一排序（按 red_2021_2050 降序）=====
COLS = ["red_2021_2050", "red_2021_2035", "red_2036_2050"]
df = pd.read_csv(csv_path, usecols=["GID_0"] + COLS)
d  = df.sort_values("red_2021_2050", ascending=False).reset_index(drop=True)

x = np.arange(len(d))

# 画布宽度仍随国家数自适应；高度适当加大
fig_w = max(6, 0.3 * len(d))
fig, axes = plt.subplots(3, 1, figsize=(fig_w, 9), dpi=200, sharex=True)  # ← 这里改成(3,1)并调高高度

def plot_panel(ax, col):
    y = pd.to_numeric(d[col], errors="coerce").to_numpy()
    ymin = np.minimum(0, y)
    ymax = np.maximum(0, y)

    ax.vlines(x, ymin=ymin, ymax=ymax, linewidth=1)
    ax.scatter(x, y, s=18)
    ax.axhline(0, linewidth=0.8)

    m = np.nanmax(np.abs(y)) if np.isfinite(np.nanmax(np.abs(y))) else 1.0
    ax.set_ylim(-m * 1.05, m * 1.05)
    ax.set_title(col, fontsize=14)

# 依次绘制3个指标
for ax, col in zip(axes, ["red_2021_2050", "red_2021_2035", "red_2036_2050"]):
    plot_panel(ax, col)

# 只在最后一个子图显示国家标签（这两行保持不变）
for ax in axes[:-1]:
    ax.set_xticks(x)
    ax.tick_params(labelbottom=False)

axes[-1].set_xticks(x)
axes[-1].set_xticklabels(d["GID_0"], rotation=90, ha="center")


plt.tight_layout()
plt.show()

