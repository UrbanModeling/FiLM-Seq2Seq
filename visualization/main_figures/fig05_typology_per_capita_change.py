# -*- coding: utf-8 -*-
"""
Created on Sat Nov 29 15:51:33 2025
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

# ==========================================
# 0. 全局样式设置与字典映射
# ==========================================
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['xtick.labelsize'] = 11
plt.rcParams['ytick.labelsize'] = 11

# 新增：定义 Cluster 名称映射
CLUSTER_NAMES = {
    0: "Intense vertical",
    1: "Stable",
    2: "Highly growing",
    3: "Sprawling",
    4: "Moderate vertical"
}

# ==========================================
# 1. 读取与处理数据
# ==========================================
pred_path = r"output/v18/results/results_m95v19.csv"
hist_path = r"data/merged_annex1_v9.5.csv"

# --- 1.1 历史减排量 (2001 - 2020) ---
df_hist = pd.read_csv(hist_path)
df_hist = df_hist[df_hist['year'].isin([2001, 2020])].copy()
# 计算总量 (sum)
df_hist_agg = df_hist.groupby(['cluster', 'year'])['co2'].sum().unstack(level='year')

if 2001 in df_hist_agg.columns and 2020 in df_hist_agg.columns:
    df_hist_agg['reduction'] = df_hist_agg[2001] - df_hist_agg[2020]
else:
    df_hist_agg['reduction'] = 0
df_hist_final = df_hist_agg[['reduction']].reset_index()

# --- 1.2 情景减排量 (2021 - 2050) ---
df_pred = pd.read_csv(pred_path)
target_scenarios = ['BAU', 'SSP1', 'SSP5']
df_pred = df_pred[
    (df_pred['scenario'].isin(target_scenarios)) & 
    (df_pred['year'].isin([2021, 2050]))
].copy()

cols_to_sum = ['co2_mu', 'co2_q05', 'co2_q95']
df_pred_agg = df_pred.groupby(['cluster', 'scenario', 'year'])[cols_to_sum].sum().reset_index()

df_pivot = df_pred_agg.pivot_table(
    index=['cluster', 'scenario'], 
    columns='year', 
    values=cols_to_sum
)
df_pivot.columns = [f'{col}_{year}' for col, year in df_pivot.columns]
df_pivot = df_pivot.reset_index()

# 计算指标
df_pivot['reduction_mu'] = df_pivot['co2_mu_2021'] - df_pivot['co2_mu_2050']
# 减排量最大值 = 2021期望 - 2050最小值(q05)
df_pivot['reduction_max'] = df_pivot['co2_mu_2021'] - df_pivot['co2_q05_2050']
# 减排量最小值 = 2021期望 - 2050最大值(q95)
df_pivot['reduction_min'] = df_pivot['co2_mu_2021'] - df_pivot['co2_q95_2050']

# ==========================================
# 2. 准备绘图
# ==========================================
clusters = sorted(list(set(df_pivot['cluster'].unique()) | set(df_hist_final['cluster'].unique())))
y_base = np.arange(len(clusters))

# ==========================================
# 3. 绘制图形 (Horizontal Layout)
# ==========================================
# 动态调整高度
fig, ax = plt.subplots(figsize=(5, 3.5))

# 3.1 绘制历史数据 (灰色宽条，作为背景或底层)
# 位置偏移: 为了不和须线重叠，我们可以把历史条放在最下方位置
# 或者模仿图片，让历史条占据一部分空间
bar_height = 0.9
hist_vals = [df_hist_final.set_index('cluster')['reduction'].get(c, 0) for c in clusters]

# 绘制灰色柱子
# y_base - 0.3 是位置
ax.barh(
    y_base, 
    hist_vals, 
    height=bar_height, 
    color='white', 
    edgecolor='black',
    lw=1.2,
    label='History',
    alpha=0.5,
    zorder=1
)

# 3.2 绘制预测数据 (彩色须线 + 黄点)
# 定义样式 (参考图片)
colors = {
    'SSP5': '#C0392B',  # 深红
    'BAU':  '#E67E22',  # 橙色
    'SSP1': '#2C3E50'   # 深蓝
}
# 定义偏移量 (让线条在Y轴上错开)
# SSP5在上, BAU中, SSP1在下
offsets = {'SSP5': 0.15, 'BAU': 0.0, 'SSP1': -0.15}

# 控制遍历顺序，确保图例顺序
scenarios_ordered = ['SSP5', 'BAU', 'SSP1']

for scen in scenarios_ordered:
    subset = df_pivot[df_pivot['scenario'] == scen].set_index('cluster')
    
    y_vals = [subset.loc[c, 'reduction_mu'] if c in subset.index else np.nan for c in clusters]
    y_max = [subset.loc[c, 'reduction_max'] if c in subset.index else np.nan for c in clusters]
    y_min = [subset.loc[c, 'reduction_min'] if c in subset.index else np.nan for c in clusters]
    
    # 误差计算 (xerr)
    xerr_left = np.array(y_vals) - np.array(y_min)
    xerr_right = np.array(y_max) - np.array(y_vals)
    xerr = [xerr_left, xerr_right]
    
    # 1. 绘制误差线 (模拟图中的粗条)
    # 使用 thicker linewidth 来模仿 "box" 的感觉
    ax.errorbar(
        x=y_vals,
        y=y_base + offsets[scen],
        xerr=xerr,
        fmt='none',       # 不画默认的点
        ecolor=colors[scen],
        elinewidth=2.2,     # 线宽加粗，模仿Bar
        capsize=0,        # 无横杠
        label=scen,
        zorder=2,
        alpha=0.9
    )
    
    # 2. 绘制黄色圆点 (均值)
    ax.scatter(
        y_vals,
        y_base + offsets[scen],
        color=colors[scen],  
        s=33,             # 点的大小
        zorder=3,
        edgecolor='none'
    )

# ==========================================
# 4. 装饰与标签
# ==========================================
ax.set_yticks(y_base)
# 【修改处】将原始的 clusters 数字映射为具体名称
ax.set_yticklabels([CLUSTER_NAMES.get(c, str(c)) for c in clusters])

ax.set_xlabel('Total Emission Reduction (t)')
ax.set_title('Emission Reduction: 2001-2020 & 2021-2050', fontsize=11.5)

ax.xaxis.set_major_locator(MaxNLocator(nbins=4))

# X轴网格
ax.axvline(0, color='black', linewidth=0.8, linestyle='-') # 0线

# 去除多余边框
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_visible(False) # 左侧线也可以去掉，更干净

# 图例优化
handles, labels = ax.get_legend_handles_labels()
# 调整顺序（如果需要）
ax.legend(handles, labels, loc='lower right', frameon=False, fontsize=10)

plt.tight_layout()
plt.show()