# -*- coding: utf-8 -*-
"""
Modified: Density plot with correct 10^n axis labels
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import gaussian_kde
from matplotlib.ticker import FuncFormatter, MultipleLocator, MaxNLocator

plt.rcParams['font.family'] = 'Arial'
plt.rcParams['mathtext.default'] = 'regular'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['xtick.labelsize'] = 11
plt.rcParams['ytick.labelsize'] = 11

# 1. Load
file_path = r"output/v19_final/results/m95v19_gp.csv"
df = pd.read_csv(file_path)

# 2. Process
target_scenarios = ['BAU']
df_filtered = df[(df['scenario'].isin(target_scenarios)) & (df['year'] == 2050)].copy()

# Drop zeros for the log scale
df_filtered = df_filtered[df_filtered['co2_mu'] > 0]
df_agg = df_filtered['co2_mu']

# Transform and summarize
data_transformed = np.log10(df_agg)

mu = data_transformed.mean()
sigma = data_transformed.std()
low_bound = mu - sigma  
high_bound = mu + sigma 

# 3. Density (KDE)
x_grid = np.linspace(data_transformed.min() - 0.5, data_transformed.max() + 0.5, 1000)
kde = gaussian_kde(data_transformed)
y_grid = kde(x_grid)

# 4. Plot
fig, ax = plt.subplots(figsize=(5, 3.5))

# Colors
color_low = '#c1272d'
color_mid = '#2e3192'
color_high = '#662d91'

# Fill
ax.fill_between(x_grid, y_grid, where=(x_grid <= low_bound), color=color_low, alpha=0.9, label='Low Emitters')
ax.fill_between(x_grid, y_grid, where=((x_grid > low_bound) & (x_grid < high_bound)), color=color_mid, alpha=0.9, label='Average')
ax.fill_between(x_grid, y_grid, where=(x_grid >= high_bound), color=color_high, alpha=0.8, label='High Emitters')

# Outline and dividers
ax.plot(x_grid, y_grid, color='black', linewidth=1)
ax.axvline(low_bound, color='silver', linestyle='--', linewidth=1.5, zorder=5)
ax.axvline(high_bound, color='silver', linestyle='--', linewidth=1.5, zorder=5)

# Annotations
def get_text_y(mask):
    subset = y_grid[mask]
    return subset.max() * 0.5 if len(subset) > 0 else 0

text_y_low = get_text_y(x_grid <= low_bound)
text_y_mid = y_grid.max() * 0.9
text_y_high = get_text_y(x_grid >= high_bound)

ax.text(low_bound - 0.5, text_y_low + 0.05, f'Low Emitters\n$\\leq \\bar{{X}} - 1SD$', color=color_low, ha='right', va='center')
ax.text(mu - 1.4, text_y_mid, 'Average', color=color_mid, ha='center', va='bottom')
ax.text(high_bound + 0.4, text_y_high + 0.05, f'High Emitters\n$\\geq \\bar{{X}} + 1SD$', color=color_high, ha='left', va='center')

# Ticks at integer powers of ten
ax.set_xticks([-3, 0, 3, 6])

# ==========================================

ax.set_xlabel('Urban CO$_2$ Emissions, log scale (t)', fontsize=11) 
ax.set_ylabel('Density (Probability)')
ax.set_title('Urban CO$_2$ Emissions, 2050 BAU', fontsize=11) 

# Styling
ax.grid(True, axis='y', linestyle='-', alpha=0.2, color='lightgrey')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['left'].set_visible(False)
for spine in ax.spines.values():
    spine.set_edgecolor('black')
    
ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
ax.set_ylim(bottom=0)
ax.set_xlim(x_grid.min(), x_grid.max())

plt.tight_layout()
plt.show()