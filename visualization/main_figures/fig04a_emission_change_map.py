# -*- coding: utf-8 -*-
"""
Combined CO₂ Reductions Map (2021 -> 2050) - v19 Layout Style
- Metric: co2_delta = co2_mu(2021) - co2_mu(2050) (Positive = Reduction)
- Layout: Top Global + Bottom 3 Local (Compact layout from map_co2_merge_v19)
"""

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, BoundaryNorm
from matplotlib.cm import ScalarMappable
from shapely.geometry import LineString, box, Point
from pyproj import CRS

plt.rcParams.update({
    'font.family': 'Arial',
})

# ====== Paths (multi-year CSV) ======
CSV = r"output/v18/results/results_m95v19.csv"
CITY_SHP = r"data/raw/Annex1_city.shp"
COUNTRY_SHP = r"data/raw/geoBoundariesCGAZ_ADM0.shp"

# ====== Parameters ======
SCENARIO = "BAU"
YEAR_START = 2021
YEAR_END   = 2050
TITLE = f"CO2 Reductions ({YEAR_START}-{YEAR_END}) — {SCENARIO}"

# ====== Layout ======
FIGSIZE = (12, 10)
BG_FACE = "#e0e0e0"
BG_EDGE = "#aaaaaa"
POINT_SIZE = 10
EDGE_LW = 0.1
SPINE_COLOR = "#aaaaaa"
SPINE_LW = 2.0

# Colormap (blue = reduction, red = increase)
CMAP_NAME = "RdBu" 
CMAP_LOW, CMAP_HIGH = 0.1, 0.9
LEGEND_BINS = 5

# Projection
GRID_LON_STEP = 60
GRID_LAT_STEP = 30
LAT_MIN, LAT_MAX = -60, 85
LON_MIN, LON_MAX = -180, 180

# Inset boxes
BOX_PARAMS = [
    ("EA", -7_500_000.0, 3_500_000.0, 1_800_000.0),
    ("WE",   -300_000.0, 4_800_000.0, 1_200_000.0),
    ("JP", 11_400_000.0, 3_300_000.0, 1_200_000.0),
]
BOX_EDGE_COLOR = "#e53935"
BOX_EDGE_LW = 1.6

# ====== Projection helpers ======
try:
    ROBIN_CRS = CRS.from_string("ESRI:54030")
except Exception:
    ROBIN_CRS = CRS.from_string("+proj=robin")

def ensure_crs(gdf, epsg=4326):
    return gdf.set_crs(epsg=epsg) if gdf.crs is None else gdf

def build_graticule(lon_step=30, lat_step=15):
    lines = []
    for lat in range(LAT_MIN, LAT_MAX + 1, lat_step):
        lons = np.linspace(LON_MIN, LON_MAX, 721)
        coords = [(lon, lat) for lon in lons]
        lines.append(LineString(coords))
    for lon in range(LON_MIN, LON_MAX + 1, lon_step):
        lats = np.linspace(LAT_MIN, LAT_MAX, 481)
        coords = [(lon, lat) for lat in lats]
        lines.append(LineString(coords))
    grat = gpd.GeoDataFrame(geometry=lines, crs="EPSG:4326")
    return grat.to_crs(ROBIN_CRS)

def build_map_frame(lon_min=LON_MIN, lon_max=LON_MAX, lat_min=LAT_MIN, lat_max=LAT_MAX, n=720):
    lons = np.linspace(lon_min, lon_max, n)
    lats = np.linspace(lat_min, lat_max, n)
    top    = [(lon, lat_max) for lon in lons]
    right  = [(lon_max, lat) for lat in lats[::-1]]
    bottom = [(lon, lat_min) for lon in lons[::-1]]
    left   = [(lon_min, lat) for lat in lats]
    ring = top + right + bottom + left + [top[0]]
    frame = gpd.GeoSeries([LineString(ring)], crs="EPSG:4326").to_crs(ROBIN_CRS)
    return frame

def project_point(lon, lat):
    return gpd.GeoSeries([Point(lon, lat)], crs="EPSG:4326").to_crs(ROBIN_CRS).geometry.iloc[0].coords[0]

def truncate_colormap(base_cmap_name, minval=0.3, maxval=0.7, n=256):
    base = plt.get_cmap(base_cmap_name)
    new_colors = base(np.linspace(minval, maxval, n))
    return LinearSegmentedColormap.from_list(f"trunc_{base.name}", new_colors)

# ====== 1. Change between years ======
print("Loading data and calculating Delta...")
df = pd.read_csv(CSV, low_memory=False)
df = df[df["scenario"] == SCENARIO].copy()
df = df[df["year"].isin([YEAR_START, YEAR_END])].copy()

# Pivot by year and difference
pivot = df.pivot_table(index="UID", columns="year", values="co2_mu")
pivot["co2_delta"] = pivot.get(YEAR_START) - pivot.get(YEAR_END) # 2021 - 2050
delta = pivot[["co2_delta"]].reset_index().dropna(subset=["co2_delta"])
delta["UID"] = delta["UID"].astype(str).str.strip()

# Join geometry
gdf_city = gpd.read_file(CITY_SHP)
gdf_city["UID"] = gdf_city["UID"].astype(str).str.strip()
gdf_city = gdf_city.merge(delta, on="UID", how="inner")
gdf_city = gdf_city[gdf_city.geometry.notna()].copy()
gdf_city = ensure_crs(gdf_city, 4326)

gdf_ctry = gpd.read_file(COUNTRY_SHP)
gdf_ctry = gdf_ctry[gdf_ctry.geometry.notna()].copy()
gdf_ctry = ensure_crs(gdf_ctry, 4326)

# Clip and project
clip_poly = box(LON_MIN, LAT_MIN, LON_MAX, LAT_MAX)
gdf_ctry = gpd.clip(gdf_ctry, clip_poly)

if gdf_city.geom_type.isin(["Point", "MultiPoint"]).all():
    def _keep_pt(geom):
        if geom.is_empty: return False
        if geom.geom_type == "Point":
            return (LON_MIN <= geom.x <= LON_MAX) and (LAT_MIN <= geom.y <= LAT_MAX)
        return any((LON_MIN <= p.x <= LON_MAX) and (LAT_MIN <= p.y <= LAT_MAX) for p in geom.geoms)
    gdf_city = gdf_city[gdf_city.geometry.apply(_keep_pt)].copy()
else:
    gdf_city = gpd.clip(gdf_city, clip_poly)

print("Projecting...")
gdf_ctry = gdf_ctry.to_crs(ROBIN_CRS)
gdf_city = gdf_city.to_crs(ROBIN_CRS)

# ====== Calculate Colormap Bins (Global) ======
# Bin edges (ascending)
CUSTOM_BINS = [-30_000_000, -100_000, -10, 10, 100_000, 42_000_000] 

CMAP_OBJ = truncate_colormap(CMAP_NAME, CMAP_LOW, CMAP_HIGH)
vals = gdf_city["co2_delta"].to_numpy() if not gdf_city.empty else np.array([])

# Fixed bins
if len(CUSTOM_BINS) >= 2:
    edges = np.array(CUSTOM_BINS)
    n_bins = len(edges) - 1
    
    # Evenly sample the colormap
    positions = (np.arange(n_bins) + 0.5) / n_bins
    _colors = [CMAP_OBJ(p) for p in positions]
    
    PLOT_CMAP = ListedColormap(_colors)
    
    # Map values to fixed bins (clip out-of-range values)
    PLOT_NORM = BoundaryNorm(edges, PLOT_CMAP.N, clip=True)
    BIN_EDGES = edges
else:
    # Fallback without bins
    PLOT_CMAP = CMAP_OBJ
    PLOT_NORM = None
    BIN_EDGES = None

# ====== 3. Plot ======
print("Plotting...")
fig = plt.figure(figsize=FIGSIZE, dpi=150)

# Layout
gs = GridSpec(2, 3, 
              height_ratios=[5.5, 1], 
              hspace=-0.6,
              wspace=-0.35,  
              left=0.25, right=0.85, top=0.95, bottom=0.05)

# --- Global map ---
ax_main = fig.add_subplot(gs[0, :])

# Background and graticule
gdf_ctry.plot(ax=ax_main, facecolor=BG_FACE, edgecolor=BG_EDGE, linewidth=0.2, zorder=0)
graticule = build_graticule(GRID_LON_STEP, GRID_LAT_STEP)
frame_outline = build_map_frame()
graticule.plot(ax=ax_main, color="#bbbbbb", linewidth=0.3, linestyle="--", zorder=0.5)
frame_outline.plot(ax=ax_main, color="black", linewidth=1.0, zorder=5)

# Cities
plot_kwargs = dict(column="co2_delta", cmap=PLOT_CMAP, norm=PLOT_NORM, legend=False)
if gdf_city.geom_type.isin(["Point", "MultiPoint"]).all():
    gdf_city.plot(ax=ax_main, markersize=POINT_SIZE, zorder=1, **plot_kwargs)
else:
    gdf_city.plot(ax=ax_main, edgecolor="none", linewidth=EDGE_LW, zorder=1, **plot_kwargs)

# Inset colorbar
if BIN_EDGES is not None:
    # Lower left
    cax = ax_main.inset_axes([0.10, 0.15, 0.02, 0.35]) 
    sm = ScalarMappable(norm=PLOT_NORM, cmap=PLOT_CMAP)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation='vertical', spacing='uniform', drawedges=True)
    cbar.set_ticks(BIN_EDGES)
    # Tick label format
    cbar.set_ticklabels([f"{x:.2g}" for x in BIN_EDGES])
    cbar.ax.tick_params(labelsize=10)

# Hide frame and axis labels
ax_main.axis("off")

# Longitude/latitude labels
lons_for_label = list(range(LON_MIN, LON_MAX + 1, GRID_LON_STEP))
for lon in lons_for_label[1:-1]:
    try:
        x, y = project_point(lon, LAT_MIN + 1e-6)
        ax_main.text(x, y, f"{abs(lon)}°", ha="center", va="top", fontsize=10, color="gray")
    except: pass


# Manual GridSpec layout (no tight_layout)
plt.show()