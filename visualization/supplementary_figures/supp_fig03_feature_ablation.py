# -*- coding: utf-8 -*-
"""
Modified: Multi-subplot Bar Chart (Highlight Max with Light Red)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# 0. 全局样式设置
# ==========================================
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 9
plt.rcParams['axes.labelsize'] = 9
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9

# —— 输入文件 ——
CSV_PATH = r"output/v19_fi_ablation/summary/all_ablation_feature_v19_a.csv"

# 指定要画的5个变量 (顺序固定)
TARGET_FEATURES = ['pop', 'gdp', 'cropland_area', 'forest_area', 'builtup_area']

def plot_grid_bars_highlight_max(csv_path):
    # 1. 读取数据
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"File not found: {csv_path}")
        return

    if 'GID_0' not in df.columns:
        print("Error: Column 'GID_0' not found.")
        return

    # 2. 数据清洗与筛选
    df = df[df['feature'].isin(TARGET_FEATURES)].copy()
    df['rel_increase_mean'] = pd.to_numeric(df['rel_increase_mean'], errors='coerce')
    df = df.dropna(subset=['rel_increase_mean'])

    # 3. 获取所有国家列表 (排序)
    countries = df['GID_0'].unique()
    countries.sort()
    n_countries = len(countries)

    # 4. 设置画布 (7行6列)
    rows, cols = 7, 6
    fig, axes = plt.subplots(rows, cols, figsize=(9, 7), constrained_layout=True)
    axes_flat = axes.flatten()

    # 5. 循环绘制每个国家
    for i, ax in enumerate(axes_flat):
        if i < n_countries:
            country_code = countries[i]
            
            # 获取该国家的数据并聚合
            country_df = df[df['GID_0'] == country_code]
            vals = country_df.groupby('feature')['rel_increase_mean'].mean().reindex(TARGET_FEATURES, fill_value=0)
            
            # === 核心修改：计算颜色 ===
            # 找到最大值的索引
            max_val = vals.max()
            
            # 生成颜色列表
            bar_facecolors = []
            bar_edgecolors = []
            
            for v in vals:
                if v == max_val:
                    # 最大值：淡红色填充，深色边框
                    bar_facecolors.append('#ff9999') 
                    bar_edgecolors.append('#cc3333')
                else:
                    # 其他：透明填充，灰色边框
                    bar_facecolors.append('none')    
                    bar_edgecolors.append('grey')

            # 绘制柱状图
            bars = ax.bar(
                x=range(len(TARGET_FEATURES)), 
                height=vals, 
                color=bar_facecolors, 
                edgecolor=bar_edgecolors,
                linewidth=1.0 # 稍微加粗边框以保证透明柱子可见
            )
            
            # 设置标题 (国家代码)
            ax.set_title(country_code, pad=3)
            
            # 设置坐标轴
            ax.axhline(0, color='grey', linewidth=0.8)
            ax.set_xticks(range(len(TARGET_FEATURES)))
            
            # 仅在最后一行显示标签
            if i >= (rows - 1) * cols: 
                ax.set_xticklabels(TARGET_FEATURES, rotation=45, ha='right')
            else:
                ax.set_xticklabels([])
            
            # 简化边框
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            # ax.grid(axis='y', linestyle='--', alpha=0.3) # 可选：如果觉得网格乱可以注释掉
            
        else:
            ax.axis('off')

#    plt.suptitle("Ablation", y=1.05)
    
    # 手动添加图例说明
    from matplotlib.lines import Line2D
    legend_elements = [
        plt.Rectangle((0,0),1,1, facecolor='#ff9999', edgecolor='#cc3333', label='Max Impact Feature'),
        plt.Rectangle((0,0),1,1, facecolor='none', edgecolor='grey', label='Other Features')
    ]
    fig.legend(handles=legend_elements, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04))

    plt.show()

if __name__ == "__main__":
    plot_grid_bars_highlight_max(CSV_PATH)