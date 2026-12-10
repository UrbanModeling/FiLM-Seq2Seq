# -*- coding: utf-8 -*-
"""
Created on Sun Dec 14 16:46:39 2025
"""

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

# Style
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 11

# 1. Load
df = pd.read_csv(r"output/v18/silhouette_v4.csv")

# Best k
best_row = df.loc[df['silhouette_score'].idxmax()]
best_k = best_row['k']
max_score = best_row['silhouette_score']

# 2. Plot
fig, ax = plt.subplots(figsize=(5, 3))
ax.plot(df['k'], df['silhouette_score'], marker='.', color='#2e3192', linewidth=1)

# Highlight band
ax.axvspan(best_k - 0.3, best_k + 0.3, color='#2e3192', alpha=0.15, linewidth=0, label='Max Score Region')

# 3. Axes and labels
ax.set_xlabel('k (Number of Clusters)')
ax.set_ylabel('Silhouette Score')

# Mark the best k (optional)
ax.text(best_k, max_score, f'k={int(best_k)}, Score={max_score:.3f}', 
        ha='center', va='bottom', fontweight='bold', color='#2e3192')

# Integer x ticks
ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
ax.grid(True, linestyle='--', lw=0.5, alpha=0.6)
ax.margins(y=0.12)

plt.tight_layout()
plt.show()