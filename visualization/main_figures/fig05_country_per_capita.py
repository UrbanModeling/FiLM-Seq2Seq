# -*- coding: utf-8 -*-
"""
Created on Thu Nov 27 20:09:08 2025
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator, MultipleLocator
from adjustText import adjust_text

plt.rcParams['font.family'] = 'Arial'

# --- 颜色设置 ---
plt.rcParams['text.color'] = 'black'
plt.rcParams['axes.labelcolor'] = 'black'
plt.rcParams['xtick.color'] = 'black'
plt.rcParams['ytick.color'] = 'black'

# --- 大小设置 ---
plt.rcParams['font.size'] = 11      
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['xtick.labelsize'] = 11
plt.rcParams['ytick.labelsize'] = 11

# 1. 读取数据
file_path = r"output/v19_final/results/m95v19_gp.csv"
df = pd.read_csv(file_path)

# 2. 数据预处理
target_scenarios = ['BAU']
df_filtered = df[df['scenario'].isin(target_scenarios)].copy()
df_filtered = df_filtered[df_filtered['year'] == 2050]
df_filtered = df_filtered[df_filtered['pop'] > 0]

# --- 计算国家人均碳排放 ---
df_agg = df_filtered.groupby(['GID_0', 'scenario']).agg({
    'co2_mu': 'sum',  # 汇总国家总排放
    'pop': 'sum'      # 汇总国家总人口
}).reset_index()

df_agg['per_capita_co2'] = df_agg['co2_mu'] / df_agg['pop']

# 【新增】对人口进行 log10 转换，后续所有绘图都基于这个线性列
df_agg['pop_log'] = np.log10(df_agg['pop'])

# ==========================================
# 4. 绘图 
# ==========================================

# 设置图片大小
fig, ax = plt.subplots(figsize=(5, 3.5))

# --- 定义背景颜色分界线 ---
y_threshold = df_filtered['co2_mu'].sum() / df_filtered['pop'].sum()

# 获取数据的Y轴范围
y_min = df_agg['per_capita_co2'].min()
y_max = df_agg['per_capita_co2'].max()

# 获取 Log 后数据的 X 轴范围
x_min = df_agg['pop_log'].min()
x_max = df_agg['pop_log'].max()

# 稍微扩展一下边界
y_lim_bottom = y_min - (y_max - y_min) * 0.1
y_lim_top = y_max + (y_max - y_min) * 0.1

# 使用线性的方式扩展 X 轴边界 (因为已经是 Log 数据)
x_lim_bottom = x_min - 0.4
x_lim_top = x_max + 0.4

# --- 绘制背景色块 ---
ax.axhspan(y_threshold, y_lim_top, facecolor='#fbb4ae', alpha=0.5, zorder=0)
ax.axhspan(y_lim_bottom, y_threshold, facecolor='#b3cde3', alpha=0.5, zorder=0)

# --- 绘制分界虚线 ---
ax.axhline(y=y_threshold, color='black', linestyle='--', linewidth=1.5, alpha=0.7, zorder=1)

# --- 绘制散点 ---
# 【修改】使用 pop_log 作为 X 轴数据
ax.scatter(
    df_agg['pop_log'], 
    df_agg['per_capita_co2'], 
    c='black',       
    s=15,            
    alpha=0.9,
    zorder=2         
)

# --- 绘制所有标签并使用 adjustText ---
texts = []
# 遍历所有数据点
for idx, row in df_agg.iterrows():
    # 创建文本对象，但不立即指定位置偏移，交给 adjust_text 处理
    # 【修改】使用 pop_log 作为 X 轴坐标
    t = ax.text(
        row['pop_log'], 
        row['per_capita_co2'], 
        row['GID_0'], 
        ha='center', 
        va='center', 
        fontsize=9, # 字体稍微调小一点以免过挤
        zorder=3
    )
    texts.append(t)

# --- 坐标轴设置 ---

# 设置范围
ax.set_ylim(y_lim_bottom, y_lim_top)
ax.set_xlim(x_lim_bottom, x_lim_top) 

ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))

# 【修改】更新 X 轴标签
ax.set_xlabel('Population, log scale')
ax.set_ylabel('Per capita emissions (t)')
ax.set_title('National per capita emissions, 2050 BAU', fontsize=11) 

# 【修改】背景说明文字的 X 坐标也要对应求 log10
text_x = np.log10(20000)
ax.text(x=text_x, y=18, s="High Emissions", ha='left', va='top')
ax.text(x=text_x, y=4, s="Low Emissions", ha='left', va='bottom')

# --- 执行 adjust_text ---
# arrowprops 定义了标签连线的样式
adjust_text(texts, 
            ax=ax,
            arrowprops=dict(arrowstyle='-', color='gray', lw=0.5),
            force_points=1,      # 斥力参数，可微调
            force_text=1,        # 斥力参数，可微调
            expand_points=(2, 2) # 稍微扩大点的排斥范围
            )

plt.tight_layout()
plt.show()