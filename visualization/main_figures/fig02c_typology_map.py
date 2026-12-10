# -*- coding: utf-8 -*-
"""
Map of city typologies
"""
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from shapely.geometry import LineString, box, Point
from pyproj import CRS

plt.rcParams['font.family'] = 'Arial'

# ====== Paths and parameters ======
CSV = r"output/v18/cluster_for_plot_v18.csv"  # columns: UID, cluster
CITY_SHP = r"data/raw/Annex1_city.shp"  # column: UID
COUNTRY_SHP = r"data/raw/geoBoundariesCGAZ_ADM0.shp"

FIGSIZE = (11, 6)
POINT_SIZE = 10
EDGE_LW = 0.1
BG_FACE = "#FCFCFC"  # country fill
BG_EDGE = "#aaaaaa"  # country borders
TITLE = "Global Cities — Cluster distribution"

# ====== Plot settings ======
GRID_LON_STEP = 60  # longitude grid step (deg)
GRID_LAT_STEP = 30  # latitude grid step (deg)
LAT_LABEL_STEP = 30  # latitude label step (deg)
LABEL_FONTSIZE = 14
TITLE_FONTSIZE = 16
LEGEND_FONTSIZE = 14
LABEL_COLOR = "black"

# ====== Cluster names ======
CLUSTER_NAMES = {
    0: "Intense vertical",
    1: "Stable",
    2: "Highly growing",
    3: "Sprawling",
    4: "Moderate vertical"
}

# Clip high latitudes (WGS84)
LAT_MIN, LAT_MAX = -60, 85
LON_MIN, LON_MAX = -180, 180

# Robinson CRS
try:
    ROBIN_CRS = CRS.from_string("ESRI:54030")
except Exception:
    ROBIN_CRS = CRS.from_string("+proj=robin")

def ensure_crs(gdf, epsg=4326):
    if gdf.crs is None:
        gdf = gdf.set_crs(epsg=epsg)
    return gdf

# ====== Load ======
df = pd.read_csv(CSV, low_memory=False)
df = df.loc[:, ["UID", "cluster"]].copy()

df["UID"] = df["UID"].astype(str).str.strip()
df["cluster_num"] = pd.to_numeric(df["cluster"], errors="raise").astype(float)

# Join with geometry
gdf_city = gpd.read_file(CITY_SHP)
gdf_city["UID"] = gdf_city["UID"].astype(str).str.strip()
gdf_city = gdf_city.merge(df[["UID", "cluster_num"]], on="UID", how="inner")
gdf_city = gdf_city[gdf_city.geometry.notna()].copy()
gdf_city = ensure_crs(gdf_city, 4326)

gdf_ctry = gpd.read_file(COUNTRY_SHP)
gdf_ctry = gdf_ctry[gdf_ctry.geometry.notna()].copy()
gdf_ctry = ensure_crs(gdf_ctry, 4326)

# ====== Clip high latitudes ======
clip_poly = box(LON_MIN, LAT_MIN, LON_MAX, LAT_MAX)
gdf_ctry = gpd.clip(gdf_ctry, clip_poly)
if gdf_city.geom_type.isin(["Point", "MultiPoint"]).all():
    def _keep_pt(geom):
        if geom.is_empty: return False
        if geom.geom_type == "Point":
            lon, lat = geom.x, geom.y
            return (LON_MIN <= lon <= LON_MAX) and (LAT_MIN <= lat <= LAT_MAX)
        else:
            return any((LON_MIN <= p.x <= LON_MAX) and (LAT_MIN <= p.y <= LAT_MAX) for p in geom.geoms)
    gdf_city = gdf_city[gdf_city.geometry.apply(_keep_pt)].copy()
else:
    gdf_city = gpd.clip(gdf_city, clip_poly)

# ====== Robinson projection ======
gdf_ctry = gdf_ctry.to_crs(ROBIN_CRS)
gdf_city = gdf_city.to_crs(ROBIN_CRS)

is_point = gdf_city.geom_type.isin(["Point", "MultiPoint"]).all()

# ====== Graticule and frame ======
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

graticule = build_graticule(GRID_LON_STEP, GRID_LAT_STEP)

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

frame_outline = build_map_frame()

def project_point(lon, lat):
    return gpd.GeoSeries([Point(lon, lat)], crs="EPSG:4326").to_crs(ROBIN_CRS).geometry.iloc[0].coords[0]

# ====== Cluster colors (Set2) ======
clusters_in_order = sorted(pd.Series(df["cluster_num"]).dropna().unique())
cmap = plt.get_cmap('Set2')
colors = [cmap(i / max(len(clusters_in_order) - 1, 1)) for i in range(len(clusters_in_order))]
color_map = dict(zip(clusters_in_order, colors))
gdf_city["_color"] = gdf_city["cluster_num"].map(color_map)

# ====== Plot ======
fig, ax = plt.subplots(figsize=FIGSIZE, dpi=150)

# Country basemap
gdf_ctry.plot(ax=ax, facecolor=BG_FACE, edgecolor=BG_EDGE, linewidth=0.2, zorder=0)

# Graticule
graticule.plot(ax=ax, color="#bbbbbb", linewidth=0.3, linestyle="--", zorder=0.5)

# Cities
if is_point:
    gdf_city.plot(ax=ax, color=gdf_city["_color"], markersize=POINT_SIZE, zorder=1)
else:
    gdf_city.plot(ax=ax, color=gdf_city["_color"], edgecolor="none", linewidth=EDGE_LW, zorder=1)

# Legend
def _fmt(v):
    try:
        return str(int(v)) if float(v).is_integer() else str(v)
    except:
        return str(v)

legend_order = sorted(color_map.keys())
handles = [Patch(facecolor=color_map[c], edgecolor="none") for c in legend_order]

# Cluster names (fall back to the number)
labels = [CLUSTER_NAMES.get(int(c), _fmt(c)) for c in legend_order]

leg = ax.legend(
                handles, labels, 
                loc="lower left", 
                bbox_to_anchor=(0.1, 0.05),
                frameon=False, 
                fontsize=LEGEND_FONTSIZE
                )
if hasattr(leg, "_legend_box"):
    leg._legend_box.align = "left"

# Projection outline
frame_outline.plot(ax=ax, color="black", linewidth=1.0, zorder=5)

# Frame and title
ax.set_title(TITLE, fontsize=TITLE_FONTSIZE)
for spine in ax.spines.values():
    spine.set_visible(False)
    spine.set_linewidth(1.0)
ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)

# Longitude labels (bottom)
lons_for_label = list(range(LON_MIN, LON_MAX + 1, GRID_LON_STEP))
if len(lons_for_label) > 2:
    lons_iter = lons_for_label[1:-1]
else:
    lons_iter = []
for lon in lons_iter:
    try:
        x, y = project_point(lon, LAT_MIN + 1e-6)
        ax.text(x, y, f"{abs(lon)}°{'W' if lon<0 else ('E' if lon>0 else '')}",
                ha="center", va="top", fontsize=LABEL_FONTSIZE, color=LABEL_COLOR)
    except Exception:
        pass

# Latitude labels (right)
x_min, x_max = ax.get_xlim()
x_off = (x_max - x_min) * 0.02
for lat in range(LAT_MIN, LAT_MAX + 1, LAT_LABEL_STEP):
    try:
        x, y = project_point(LON_MAX - 1e-6, lat)
        ax.text(x + x_off, y, f"{abs(lat)}°{'S' if lat<0 else ('N' if lat>0 else '')}",
                ha="left", va="center", fontsize=LABEL_FONTSIZE, color=LABEL_COLOR, clip_on=False)
    except Exception:
        pass

plt.tight_layout()
plt.show()