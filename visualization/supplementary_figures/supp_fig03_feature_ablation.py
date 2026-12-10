# -*- coding: utf-8 -*-
"""
Modified: Multi-subplot Bar Chart (Highlight Max with Light Red)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================
# 0. Style
# ==========================================
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['font.size'] = 9
plt.rcParams['axes.labelsize'] = 9
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9

# Inputs
CSV_PATH = r"output/v19_fi_ablation/summary/all_ablation_feature_v19_a.csv"

# Five variables (fixed order)
TARGET_FEATURES = ['pop', 'gdp', 'cropland_area', 'forest_area', 'builtup_area']

def plot_grid_bars_highlight_max(csv_path):
    # 1. Load
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        print(f"File not found: {csv_path}")
        return

    if 'GID_0' not in df.columns:
        print("Error: Column 'GID_0' not found.")
        return

    # 2. Clean and filter
    df = df[df['feature'].isin(TARGET_FEATURES)].copy()
    df['rel_increase_mean'] = pd.to_numeric(df['rel_increase_mean'], errors='coerce')
    df = df.dropna(subset=['rel_increase_mean'])

    # 3. Countries (sorted)
    countries = df['GID_0'].unique()
    countries.sort()
    n_countries = len(countries)

    # 4. Canvas (7 x 6)
    rows, cols = 7, 6
    fig, axes = plt.subplots(rows, cols, figsize=(9, 7), constrained_layout=True)
    axes_flat = axes.flatten()

    # 5. One panel per country
    for i, ax in enumerate(axes_flat):
        if i < n_countries:
            country_code = countries[i]
            
            # Aggregate this country
            country_df = df[df['GID_0'] == country_code]
            vals = country_df.groupby('feature')['rel_increase_mean'].mean().reindex(TARGET_FEATURES, fill_value=0)
            
            # Highlight the maximum
            max_val = vals.max()
            
            bar_facecolors = []
            bar_edgecolors = []
            
            for v in vals:
                if v == max_val:
                    # Max: light red fill, dark edge
                    bar_facecolors.append('#ff9999') 
                    bar_edgecolors.append('#cc3333')
                else:
                    # Others: no fill, grey edge
                    bar_facecolors.append('none')    
                    bar_edgecolors.append('grey')

            # Bars
            bars = ax.bar(
                x=range(len(TARGET_FEATURES)), 
                height=vals, 
                color=bar_facecolors, 
                edgecolor=bar_edgecolors,
                linewidth=1.0
            )
            
            # Title (country code)
            ax.set_title(country_code, pad=3)
            
            # Axes
            ax.axhline(0, color='grey', linewidth=0.8)
            ax.set_xticks(range(len(TARGET_FEATURES)))
            
            # Labels on the last row only
            if i >= (rows - 1) * cols: 
                ax.set_xticklabels(TARGET_FEATURES, rotation=45, ha='right')
            else:
                ax.set_xticklabels([])
            
            # Simplify spines
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            
        else:
            ax.axis('off')

#    plt.suptitle("Ablation", y=1.05)
    
    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        plt.Rectangle((0,0),1,1, facecolor='#ff9999', edgecolor='#cc3333', label='Max Impact Feature'),
        plt.Rectangle((0,0),1,1, facecolor='none', edgecolor='grey', label='Other Features')
    ]
    fig.legend(handles=legend_elements, loc='upper center', ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.04))

    plt.show()

if __name__ == "__main__":
    plot_grid_bars_highlight_max(CSV_PATH)