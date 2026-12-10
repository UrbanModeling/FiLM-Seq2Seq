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

# Colors
plt.rcParams['text.color'] = 'black'
plt.rcParams['axes.labelcolor'] = 'black'
plt.rcParams['xtick.color'] = 'black'
plt.rcParams['ytick.color'] = 'black'

# Sizes
plt.rcParams['font.size'] = 11      
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['xtick.labelsize'] = 11
plt.rcParams['ytick.labelsize'] = 11

# 1. Load
file_path = r"output/v19_final/results/m95v19_gp.csv"
df = pd.read_csv(file_path)

# 2. Preprocess
target_scenarios = ['BAU']
df_filtered = df[df['scenario'].isin(target_scenarios)].copy()
df_filtered = df_filtered[df_filtered['year'] == 2050]
df_filtered = df_filtered[df_filtered['pop'] > 0]

# National per-capita CO2
df_agg = df_filtered.groupby(['GID_0', 'scenario']).agg({
    'co2_mu': 'sum',
    'pop': 'sum'
}).reset_index()

df_agg['per_capita_co2'] = df_agg['co2_mu'] / df_agg['pop']

# log10 population for the x axis
df_agg['pop_log'] = np.log10(df_agg['pop'])

# ==========================================
# 4. Plot
# ==========================================

fig, ax = plt.subplots(figsize=(5, 3.5))

# Background regions
y_threshold = df_filtered['co2_mu'].sum() / df_filtered['pop'].sum()

# Y range
y_min = df_agg['per_capita_co2'].min()
y_max = df_agg['per_capita_co2'].max()

# X range (log)
x_min = df_agg['pop_log'].min()
x_max = df_agg['pop_log'].max()

# Pad the limits
y_lim_bottom = y_min - (y_max - y_min) * 0.1
y_lim_top = y_max + (y_max - y_min) * 0.1

x_lim_bottom = x_min - 0.4
x_lim_top = x_max + 0.4

# Background patches
ax.axhspan(y_threshold, y_lim_top, facecolor='#fbb4ae', alpha=0.5, zorder=0)
ax.axhspan(y_lim_bottom, y_threshold, facecolor='#b3cde3', alpha=0.5, zorder=0)

# Divider lines
ax.axhline(y=y_threshold, color='black', linestyle='--', linewidth=1.5, alpha=0.7, zorder=1)

# Scatter
ax.scatter(
    df_agg['pop_log'], 
    df_agg['per_capita_co2'], 
    c='black',       
    s=15,            
    alpha=0.9,
    zorder=2         
)

# Labels (positioned by adjustText)
texts = []
for idx, row in df_agg.iterrows():
    t = ax.text(
        row['pop_log'], 
        row['per_capita_co2'], 
        row['GID_0'], 
        ha='center', 
        va='center', 
        fontsize=9,
        zorder=3
    )
    texts.append(t)

# Axes

# Limits
ax.set_ylim(y_lim_bottom, y_lim_top)
ax.set_xlim(x_lim_bottom, x_lim_top) 

ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))

# X label
ax.set_xlabel('Population, log scale')
ax.set_ylabel('Per capita emissions (t)')
ax.set_title('National per capita emissions, 2050 BAU', fontsize=11) 

# Background captions (log10 x)
text_x = np.log10(20000)
ax.text(x=text_x, y=18, s="High Emissions", ha='left', va='top')
ax.text(x=text_x, y=4, s="Low Emissions", ha='left', va='bottom')

# adjust_text
adjust_text(texts, 
            ax=ax,
            arrowprops=dict(arrowstyle='-', color='gray', lw=0.5),
            force_points=1,
            force_text=1,
            expand_points=(2, 2)
            )

plt.tight_layout()
plt.show()