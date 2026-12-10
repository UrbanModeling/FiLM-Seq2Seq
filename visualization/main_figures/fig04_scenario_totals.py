# -*- coding: utf-8 -*-
"""
Created on Thu Nov 27 23:17:38 2025
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['xtick.labelsize'] = 11
plt.rcParams['ytick.labelsize'] = 11

# ================= 新增：定义 Cluster 名称映射 =================
CLUSTER_NAMES = {
    0: "Intense vertical",
    1: "Stable",
    2: "Highly growing",
    3: "Sprawling",
    4: "Moderate vertical"
}

# 1. 读取数据
file_path = r"output/v19_final/results/m95v19_gp.csv"
df = pd.read_csv(file_path)

# 2. 数据筛选
# 只保留 2050 年
df_2050 = df[df['year'] == 2050].copy()

# ---------------------------------------------------------
# 3. 核心步骤：数据聚合 (Aggregation)
# ---------------------------------------------------------

# A. 先计算总误差和总量 (按 Scenario 分组)
# 注意：这里假设 q05 和 q95 可以累加
df_total = df_2050.groupby('scenario')[['co2_mu', 'co2_q05', 'co2_q95']].sum()

# 按照总量 (co2_mu) 从小到大排序
df_total = df_total.sort_values(by='co2_mu', ascending=True)

# 获取排序后的 Scenario 名称列表
sorted_scenarios = df_total.index 

# B. 计算堆叠柱子的高度
df_stack = df_2050.groupby(['scenario', 'cluster'])['co2_mu'].sum().reset_index()

# 【关键修改点 1】替换 Cluster 数字为具体名字
df_stack['cluster'] = df_stack['cluster'].map(CLUSTER_NAMES).fillna(df_stack['cluster'])

df_pivot = df_stack.pivot(index='scenario', columns='cluster', values='co2_mu')

# 让堆叠数据强制遵循 Scenario 排序结果
df_pivot = df_pivot.reindex(sorted_scenarios)

# 【关键修改点 2】固定列(Cluster)的顺序，防止名字变为英文后自动按字母排序导致颜色错乱
ordered_cols = [CLUSTER_NAMES[i] for i in range(5) if CLUSTER_NAMES[i] in df_pivot.columns]
df_pivot = df_pivot[ordered_cols]

# C. 计算相对误差 (此时 df_total 已经是有序的了)
y_err_lower = df_total['co2_mu'] - df_total['co2_q05']
y_err_upper = df_total['co2_q95'] - df_total['co2_mu']
yerr = [y_err_lower, y_err_upper]

# ---------------------------------------------------------
# 4. 绘图 (模仿 Nature 风格)
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(5, 3.5))

# 自定义颜色 (模仿图示风格：浅蓝 -> 黄 -> 橙 -> 深褐)
# 这里的颜色数量需要根据你的 cluster 数量进行调整
colors = ['#BFEFFF', '#F5C75D', '#D95319', '#54270F', '#8B0000'] # 预备了5种颜色，不够会自动循环

# 绘制堆叠柱状图
df_pivot.plot(kind='bar', stacked=True, ax=ax, color=colors[:len(df_pivot.columns)], 
              width=0.8, edgecolor='none', zorder=2)

# 5. 美化图表
ax.set_xlabel('')
ax.set_ylabel('Urban CO$_2$ emissons (t)')
ax.set_title('Total Emissions, 2050', fontsize=11) 

# 去除上右边框，加粗左下边框
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_linewidth(1)
ax.spines['bottom'].set_linewidth(1)

ax.yaxis.set_major_locator(MaxNLocator(nbins=4))

# 调整 X 轴标签角度
plt.xticks(rotation=0)
plt.ylim(0, 2e10)

# 图例调整：反转顺序以匹配堆叠视觉效果
handles, labels = ax.get_legend_handles_labels()
ax.legend(handles[::-1], labels[::-1], 
          frameon=False, 
          loc='upper left',   # 改为左上角
          # bbox_to_anchor=(1, 0.5), # 删掉这行，不强制放在图外
          ncol=2,
          fontsize=11)

plt.tight_layout()
plt.show()