# -*- coding: utf-8 -*-
"""
Created on Tue Dec 16 02:41:00 2025
"""

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ================= Config =================
# Input
FILE_PATH = r"output/v18/results/results_m95v19.csv"

# Filters
TARGET_SCENARIO = 'BAU'
TARGET_COUNTRY = 'DEU'
# Years to plot
TARGET_YEARS = [2021, 2050] 

# Plot settings
STYLE_CONFIG = {
    'font.family': 'Arial',
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.figsize': (5, 4)
}
plt.rcParams.update(STYLE_CONFIG)

# Colors by year
YEAR_COLORS = {
    2021: '#4d4d4d',
    2050: 'tab:blue'
}

def plot_rank_size(file_path):
    # 1. Load
    try:
        df = pd.read_csv(file_path)
    except FileNotFoundError:
        print(f"Error: file not found - {file_path}")
        return

    # Check columns
    req_cols = ['scenario', 'GID_0', 'year', 'co2_pred']
    for col in req_cols:
        if col not in df.columns:
            print(f"Error: missing column '{col}'. Available: {df.columns.tolist()}")
            return

    # Figure
    fig, ax = plt.subplots(figsize=STYLE_CONFIG['figure.figsize'])

    # One curve per year
    found_data = False
    
    for year in TARGET_YEARS:
        # 2. Filter
        mask = (
            (df['scenario'] == TARGET_SCENARIO) & 
            (df['GID_0'] == TARGET_COUNTRY) & 
            (df['year'] == year)
        )
        df_filtered = df.loc[mask].copy()

        if df_filtered.empty:
            print(f"Warning: no data for {year} (Scenario={TARGET_SCENARIO}, Country={TARGET_COUNTRY})")
            continue
        
        found_data = True

        # 3. Rank by emissions (descending)
        df_filtered = df_filtered.sort_values(by='co2_pred', ascending=False)
        df_filtered['rank'] = range(1, len(df_filtered) + 1)
        
        # Plot data
        x = df_filtered['rank'].values
        y = df_filtered['co2_pred'].values
        
        # Color
        color = YEAR_COLORS.get(year, 'tab:red')

        # 4. Plot
        ax.scatter(x, y, 
                   alpha=0.8, 
                   s=30, 
                   edgecolors='white', 
                   linewidth=0.5, 
                   c=color, 
                   label=str(year))

    if not found_data:
        return

    # X axis: symlog
    ax.set_xscale('symlog', linthresh=1) 
    
    # loglog is the usual alternative for Zipf plots
    # ax.set_xscale('log')
    # ax.set_yscale('log')

    # Styling
    ax.set_title(f"({TARGET_COUNTRY} - {TARGET_SCENARIO})", pad=15)
    ax.set_xlabel("Rank (by Emissions)")
    ax.set_ylabel("CO$_2$ Emissions (t)")
    
    # Grid
    ax.grid(True, which="both", ls="--", alpha=0.3)
    
    # Legend
    ax.legend(title="Year", frameon=False)

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    plot_rank_size(FILE_PATH)