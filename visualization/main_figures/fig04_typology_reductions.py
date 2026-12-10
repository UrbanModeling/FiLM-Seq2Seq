# -*- coding: utf-8 -*-
"""
Created on Thu Nov 27 23:45:29 2025
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

# ==========================================
# 0. 全局样式设置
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
file_path = r"output/v19_final/results/m95v19_gp.csv"
df = pd.read_csv(file_path)

# 筛选条件
target_scenarios = ['SSP1', 'BAU', 'SSP5'] 
target_years = [2021, 2050]

# 1.1 筛选出目标情景和年份的数据
df_filtered = df[
    (df['scenario'].isin(target_scenarios)) & 
    (df['year'].isin(target_years))
].copy()

# 1.2 计算人均排放
df_filtered = df_filtered[df_filtered['pop'] > 0]
df_filtered['per_capita_co2'] = df_filtered['co2_mu'] / df_filtered['pop']

# 1.3 数据透视：将 2021 和 2050 的人均排放转为列，以便计算差值
# 注意：这里假设源数据包含 'UID' 作为城市的唯一标识符。
pivot_df = df_filtered.pivot_table(
    index=['UID', 'cluster', 'scenario'], 
    columns='year', 
    values='per_capita_co2',
    aggfunc='first'
).dropna()

# 1.4 计算人均减排量 (2021年人均 - 2050年人均)
# 如果你想看“变化量”(负数代表减排，正数代表增排)，可以改为 pivot_df[2050] - pivot_df[2021]
pivot_df['reduction'] = pivot_df[2021] - pivot_df[2050]

# 重置索引，恢复为普通 DataFrame 以便后续绘图
plot_df = pivot_df.reset_index()


# ==========================================
# 2. 准备绘图数据
# ==========================================
clusters = sorted(plot_df['cluster'].unique())
x_base = np.arange(len(clusters))


# 调整位置参数 (让箱子变窄，间距紧凑)
box_width = 0.1
offsets = [-0.25, 0, 0.25] 

# 颜色定义 (参考图片风格)
colors = {
    'SSP1': '#2C3E50',  # 深蓝/藏青 (Dark Blue)
    'BAU':  '#F39C12',  # 橙黄 (Orange/Gold)
    'SSP5': '#C0392B'   # 深红 (Dark Red)
}

# ==========================================
# 3. 绘制图形
# ==========================================
fig, ax = plt.subplots(figsize=(5, 3.5))

legend_handles = []

for i, scen in enumerate(target_scenarios):
    # 3.1 准备数据
    data_to_plot = []
    # 顺便计算中位数用于画黄点
    medians = [] 
    
    for c in clusters:
        # 筛选对应簇和情景的减排量数据
        subset = plot_df[(plot_df['cluster'] == c) & (plot_df['scenario'] == scen)]
        vals = subset['reduction'].values
        
        if len(vals) > 0:
            data_to_plot.append(vals)
            medians.append(np.median(vals))
        else:
            data_to_plot.append([])
            medians.append(np.nan)
    
    # 3.2 计算位置
    positions = x_base + offsets[i]
    color = colors[scen]
    
    # 3.3 绘制箱型图 (基础结构)
    # showcaps=False: 去掉上下横杠 (复刻风格关键)
    # showfliers=False: 去掉离群点
    bp = ax.boxplot(
        data_to_plot,
        positions=positions,
        widths=box_width,
        whis=(10, 90),
        patch_artist=True,
        showcaps=False,       # 【风格】不显示横杠
        showfliers=False,     # 不显示异常值
        medianprops={'visible': False}, # 【风格】隐藏默认的中位数线
        whiskerprops={'linewidth': 1.5, 'color': color} # 须线颜色与箱体一致
    )
    
    # 3.4 样式细化 (箱体颜色)
    for patch in bp['boxes']:
        patch.set_facecolor(color)
        patch.set_edgecolor(color) # 边框同色
        patch.set_alpha(0.9)
    
    # 3.5 【风格核心】绘制黄色圆点 (中位数)
    # zorder=5 保证点在箱子上面
    ax.scatter(
        positions, 
        medians, 
        color='#FFFF00', # 亮黄色
        s=20,            # 点的大小
        zorder=5, 
        edgecolor='none',
        label=scen if i == 0 else "" # 仅用于生成图例，防止重复
    )
    
    # 手动创建图例句柄 (因为scatter和boxplot混合)
    from matplotlib.patches import Patch
    legend_handles.append(Patch(facecolor=color, edgecolor='none', label=scen))

# ==========================================
# 4. 装饰与标签
# ==========================================
ax.set_xticks(x_base)
# 【修改处】将原始的 clusters 数字映射为具体名称，并设置倾斜防止文字重叠
ax.set_xticklabels([CLUSTER_NAMES.get(c, str(c)) for c in clusters], rotation=-15, ha='center')

# 建议注释掉写死的 Y 轴范围，让 matplotlib 自动适应包含负数在内的减排数据
ax.set_ylim(bottom=-5.9, top=17.9)

ax.set_ylabel('Per Capita CO2 Reduction (t)')
ax.set_title('Per Capita CO2 Reduction, 2021-2050', fontsize=11)

ax.yaxis.set_major_locator(MaxNLocator(nbins=4))

# 图例设置
ax.legend(handles=legend_handles, frameon=False, loc='upper right')

# 网格与边框
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
for spine in ax.spines.values():
    spine.set_edgecolor('black')

plt.tight_layout()
plt.show()