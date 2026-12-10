# -*- coding: utf-8 -*-
"""
Created on Sun Dec 14 16:46:39 2025
"""

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# 全局风格设置
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 11

# 1. 读取数据
df = pd.read_csv(r"output/v18/silhouette_v4.csv")

# 找到分数最高的 k 值 (Best k)
best_row = df.loc[df['silhouette_score'].idxmax()]
best_k = best_row['k']
max_score = best_row['silhouette_score']

# 2. 绘图
fig, ax = plt.subplots(figsize=(5, 3))
ax.plot(df['k'], df['silhouette_score'], marker='.', color='#2e3192', linewidth=1)

# 绘制灰色高亮带 (宽度设为 0.5 或根据需要调整)
ax.axvspan(best_k - 0.3, best_k + 0.3, color='#2e3192', alpha=0.15, linewidth=0, label='Max Score Region')

# 3. 设置坐标轴与标签
ax.set_xlabel('k (Number of Clusters)')
ax.set_ylabel('Silhouette Score')

# 标注最优 k 值 (可选)
ax.text(best_k, max_score, f'k={int(best_k)}, Score={max_score:.3f}', 
        ha='center', va='bottom', fontweight='bold', color='#2e3192')

# 强制 X 轴显示整数刻度
ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
ax.grid(True, linestyle='--', lw=0.5, alpha=0.6)
ax.margins(y=0.12)

plt.tight_layout()
plt.show()