# -*- coding: utf-8 -*-
"""
Created on Tue Dec 16 02:41:00 2025
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ================= 配置区 =================
# 文件路径
FILE_PATH = r"output/v18/results/results_m95v19.csv"

# 筛选条件
TARGET_SCENARIO = 'BAU'
TARGET_COUNTRY = 'DEU'
# 【修改点1】改为列表，包含2021和2050
TARGET_YEARS = [2021, 2050] 

# 绘图设置
STYLE_CONFIG = {
    'font.family': 'Arial',
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.figsize': (5, 4) # 稍微加宽一点以便放下图例
}
plt.rcParams.update(STYLE_CONFIG)

# 定义颜色字典，区分年份
YEAR_COLORS = {
    2021: '#4d4d4d',   # 深灰 (历史/基准)
    2050: 'tab:blue'   # 蓝色 (未来/预测)
}

def plot_rank_size(file_path):
    # 1. 读取数据
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: 文件未找到 - {file_path}")
        return

    # 检查列名
    req_cols = ['scenario', 'GID_0', 'year', 'co2_pred']
    for col in req_cols:
        if col not in df.columns:
            print(f"Error: 数据集中缺少列 '{col}'。可用列: {df.columns.tolist()}")
            return

    # 初始化图表
    fig, ax = plt.subplots(figsize=STYLE_CONFIG['figure.figsize'])

    # 【修改点2】循环绘制年份
    found_data = False
    
    for year in TARGET_YEARS:
        # 2. 数据筛选
        mask = (
            (df['scenario'] == TARGET_SCENARIO) & 
            (df['GID_0'] == TARGET_COUNTRY) & 
            (df['year'] == year)
        )
        df_filtered = df.loc[mask].copy()

        if df_filtered.empty:
            print(f"Warning: 未找到 {year} 年的数据 (Scenario={TARGET_SCENARIO}, Country={TARGET_COUNTRY})")
            continue
        
        found_data = True

        # 3. 计算排名
        # 按排放量降序排列
        df_filtered = df_filtered.sort_values(by='co2_pred', ascending=False)
        # 生成排名 (1, 2, 3, ...)
        df_filtered['rank'] = range(1, len(df_filtered) + 1)
        
        # 获取绘图数据
        x = df_filtered['rank'].values
        y = df_filtered['co2_pred'].values
        
        # 获取颜色
        color = YEAR_COLORS.get(year, 'tab:red') # 默认红色

        # 4. 绘图
        ax.scatter(x, y, 
                   alpha=0.8, 
                   s=30, 
                   edgecolors='white', 
                   linewidth=0.5, 
                   c=color, 
                   label=str(year)) # 添加 label 用于图例

    if not found_data:
        return

    # 设置 X 轴为 symlog (对称对数坐标)
    ax.set_xscale('symlog', linthresh=1) 
    
    # 也可以尝试 loglog (双对数坐标)，这是 Zipf 定律常用的
    # ax.set_xscale('log')
    # ax.set_yscale('log')

    # 装饰图表
    ax.set_title(f"({TARGET_COUNTRY} - {TARGET_SCENARIO})", pad=15)
    ax.set_xlabel("Rank (by Emissions)")
    ax.set_ylabel("CO$_2$ Emissions (t)")
    
    # 添加网格
    ax.grid(True, which="both", ls="--", alpha=0.3)
    
    # 【修改点3】添加图例
    ax.legend(title="Year", frameon=False)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_rank_size(FILE_PATH)