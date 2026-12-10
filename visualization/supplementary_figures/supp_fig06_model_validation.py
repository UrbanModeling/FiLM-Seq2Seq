# -*- coding: utf-8 -*-
"""
Supplementary Data Fig. 6: model validation comparison
- 2x3 layout with five subplots: Proposed, LSTM, RF, XGBoost, Transformer
- Shared style
- Shows RMSE
- Shared colorbar on the right
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import MaxNLocator, ScalarFormatter
from sklearn.metrics import r2_score, mean_squared_error

# ==========================================
# 1. Style
# ==========================================
FONT_FAMILY        = 'Arial'
WEIGHT             = 'normal'
BASE_FONTSIZE      = 8        
AXLABEL_FONTSIZE   = 10
TICKLABEL_FONTSIZE = 9
TEXT_FONTSIZE      = 10
TITLE_FONTSIZE     = 11
N_XTICKS           = 5
N_YTICKS           = 5
FIGSIZE            = (10, 6.5)
DPI                = 200
SAVE_DPI           = 300
BINS               = 200
OUTPUT_PATH        = r"output/figures/Supplementary_Data_Fig_6.png"

# Fonts
plt.rcParams['font.family'] = FONT_FAMILY
plt.rcParams['font.size']   = BASE_FONTSIZE
plt.rcParams['font.weight'] = WEIGHT

# ==========================================
# 2. Data sources
# ==========================================
DATA_SOURCES = [
    {
        "name": "Proposed",
        "path": r"output/v19_cv5/city/annexI_all_cv5_v19_nomc.csv"
    },
    {
        "name": "LSTM",
        "path": r"output/v19_lstm_cv5/city/annexI_all_cv5_simple.csv"
    },
    {
        "name": "Random Forest",
        "path": r"output/v19_rf_cv5/city/annexI_all_cv5_rf.csv"
    },
    {
        "name": "XGBoost",
        "path": r"output/v19_xgboost_cv5/city/annexI_all_cv5_xgboost.csv"
    },
    {
        "name": "Transformer",
        "path": r"output/v19_transformer_cv5/city/annexI_all_cv5_transformer.csv"
    }
]

X_COL, Y_COL = "co2_true", "co2_pred"

# ==========================================
# 3. Zero-aware tick formatter
# ==========================================
class NoZeroScalarFormatter(ScalarFormatter):
    def __call__(self, x, pos=None):
        if np.isclose(x, 0.0, atol=1e-12):
            return "0"
        return super().__call__(x, pos)

def get_formatter():
    sci = NoZeroScalarFormatter(useMathText=True)
    sci.set_scientific(True)
    sci.set_powerlimits((0, 0))
    sci.set_useOffset(True)
    return sci

# 4. Plot function
# ==========================================
def load_validation_xy(csv_path, xcol, ycol):
    df = pd.read_csv(csv_path, usecols=lambda col: col in {xcol, ycol, 'split'})
    if 'split' in df.columns:
        df = df[df['split'].astype(str).str.contains("val", case=False, na=False)]
    x = df[xcol].to_numpy()
    y = df[ycol].to_numpy()
    valid = np.isfinite(x) & np.isfinite(y)
    return x[valid], y[valid]


def histogram_extent(x, y):
    x1, x99 = np.percentile(x, [0.05, 99.95])
    y1, y99 = np.percentile(y, [0.05, 99.95])
    return float(min(x1, y1)), float(max(x99, y99))


def plot_single_panel(ax, csv_path, title, xcol, ycol, shared_vmax):
    # Load
    try:
        x, y = load_validation_xy(csv_path, xcol, ycol)
    except FileNotFoundError:
        return None

    if len(x) == 0:
        return None

    # Plot limits
    lo, hi = histogram_extent(x, y)

    # Plot
    ax.scatter(x, y, s=4, c='0.75', alpha=0.25, edgecolors='none', rasterized=True)

    # 2. 2D histogram (counts)
    H, xe, ye = np.histogram2d(x, y, bins=BINS, range=[[lo, hi], [lo, hi]])
    
    # H.T matches pcolormesh orientation
    H_plot = H.T 
    
    # vmin=1: empty bins stay transparent
    mesh = ax.pcolormesh(
        xe, ye, H_plot,
        cmap='RdYlBu_r',
        shading='auto',
        norm=LogNorm(vmin=1, vmax=shared_vmax),
        alpha=0.9,
        rasterized=True
    )

    # 3. Reference lines and stats
    ax.plot([lo, hi], [lo, hi], '--', color='red', lw=1)
    
    if len(x) > 1:
        k, b = np.polyfit(x, y, 1)
        xx = np.array([lo, hi])
        ax.plot(xx, k * xx + b, lw=1, color='tab:blue')
        r2 = r2_score(x, y)
        rmse = np.sqrt(mean_squared_error(x, y))
        txt = f"Y={b:.2f}+{k:.2f}X\nRMSE={rmse:.2f}\nR²={r2:.4f}"
    else:
        txt = "N/A"

    ax.text(
        0.05, 0.95, txt, transform=ax.transAxes,
        ha='left', va='top', fontsize=TEXT_FONTSIZE,
        bbox=dict(facecolor='white', alpha=0.6, edgecolor='none', pad=3)
    )

    # Styling
    ax.set_title(title, fontsize=TITLE_FONTSIZE, pad=10)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect('equal', adjustable='box')
    ax.set_xlabel('Actual CO$_2$ emissions (t)', fontsize=AXLABEL_FONTSIZE, weight=WEIGHT)
    ax.set_ylabel('Predicted CO$_2$ emissions (t)', fontsize=AXLABEL_FONTSIZE, weight=WEIGHT)
    ax.tick_params(axis='both', which='major', labelsize=TICKLABEL_FONTSIZE)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=N_XTICKS))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=N_YTICKS))
    formatter = get_formatter()
    ax.xaxis.set_major_formatter(formatter)
    ax.yaxis.set_major_formatter(formatter)

    return mesh

# ==========================================
# 5. Main
# ==========================================
def main():
    # Use one normalization across all panels so the shared colorbar is valid.
    hist_maxima = []
    for item in DATA_SOURCES:
        x, y = load_validation_xy(item['path'], X_COL, Y_COL)
        lo, hi = histogram_extent(x, y)
        hist_maxima.append(np.histogram2d(x, y, bins=BINS, range=[[lo, hi], [lo, hi]])[0].max())
    shared_vmax = max(hist_maxima)

    fig, axes = plt.subplots(2, 3, figsize=FIGSIZE, dpi=DPI, constrained_layout=True)
    axes_flat = axes.flatten()

    last_mesh = None 

    for i, item in enumerate(DATA_SOURCES):
        ax = axes_flat[i]
        print(f"Plotting {item['name']} ...")
        mesh = plot_single_panel(ax, item['path'], item['name'], X_COL, Y_COL, shared_vmax)
        if mesh:
            last_mesh = mesh

    # Five models occupy the first five positions; remove the unused sixth panel.
    for ax in axes_flat[len(DATA_SOURCES):]:
        ax.remove()

    # Shared colorbar on the right
    if last_mesh:
        cbar = fig.colorbar(last_mesh, ax=list(axes_flat[:len(DATA_SOURCES)]),
                            fraction=0.035, aspect=35, pad=0.03)
        cbar.set_label('Count', fontsize=AXLABEL_FONTSIZE)
        cbar.ax.tick_params(labelsize=TICKLABEL_FONTSIZE)

    fig.savefig(OUTPUT_PATH, dpi=SAVE_DPI, bbox_inches='tight')
    print(f"Saved: {OUTPUT_PATH}")
    plt.close(fig)

if __name__ == "__main__":
    main()
