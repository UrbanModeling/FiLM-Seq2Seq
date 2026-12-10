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

# ====== 路径 (请确认使用包含多得份数据的 CSV) ======
# 注意：这里使用了之前计算 Delta 用的 CSV 路径，如果你的 v19 CSV 也有多年份数据，请自行替换
CSV = r"output/v18/results/results_m95v19.csv"
CITY_SHP = r"data/raw/Annex1_city.shp"
COUNTRY_SHP = r"data/raw/geoBoundariesCGAZ_ADM0.shp"

# ====== 业务参数 ======
SCENARIO = "BAU"
YEAR_START = 2021
YEAR_END   = 2050
TITLE = f"CO2 Reductions ({YEAR_START}-{YEAR_END}) — {SCENARIO}"

# ====== 视觉与布局参数 (源自 map_co2_merge_v19.py) ======
FIGSIZE = (12, 10)
BG_FACE = "#e0e0e0"
BG_EDGE = "#aaaaaa"
POINT_SIZE = 10
EDGE_LW = 0.1
SPINE_COLOR = "#aaaaaa"
SPINE_LW = 2.0

# 颜色映射 (减排量通常用红蓝/冷暖色表示: 蓝色=减排/正, 红色=增加/负)
CMAP_NAME = "RdBu" 
CMAP_LOW, CMAP_HIGH = 0.1, 0.9
LEGEND_BINS = 5

# 坐标与投影参数
GRID_LON_STEP = 60
GRID_LAT_STEP = 30
LAT_MIN, LAT_MAX = -60, 85
LON_MIN, LON_MAX = -180, 180

# 局部框定义
BOX_PARAMS = [
    ("EA", -7_500_000.0, 3_500_000.0, 1_800_000.0),
    ("WE",   -300_000.0, 4_800_000.0, 1_200_000.0),
    ("JP", 11_400_000.0, 3_300_000.0, 1_200_000.0),
]
BOX_EDGE_COLOR = "#e53935"
BOX_EDGE_LW = 1.6

# ====== 投影辅助函数 ======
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

# ====== 1. 数据处理 (Delta 计算) ======
print("Loading data and calculating Delta...")
df = pd.read_csv(CSV, low_memory=False)
df = df[df["scenario"] == SCENARIO].copy()
df = df[df["year"].isin([YEAR_START, YEAR_END])].copy()

# 透视表计算年份差值
pivot = df.pivot_table(index="UID", columns="year", values="co2_mu")
pivot["co2_delta"] = pivot.get(YEAR_START) - pivot.get(YEAR_END) # 2021 - 2050
delta = pivot[["co2_delta"]].reset_index().dropna(subset=["co2_delta"])
delta["UID"] = delta["UID"].astype(str).str.strip()

# 读取与合并几何
gdf_city = gpd.read_file(CITY_SHP)
gdf_city["UID"] = gdf_city["UID"].astype(str).str.strip()
gdf_city = gdf_city.merge(delta, on="UID", how="inner")
gdf_city = gdf_city[gdf_city.geometry.notna()].copy()
gdf_city = ensure_crs(gdf_city, 4326)

gdf_ctry = gpd.read_file(COUNTRY_SHP)
gdf_ctry = gdf_ctry[gdf_ctry.geometry.notna()].copy()
gdf_ctry = ensure_crs(gdf_ctry, 4326)

# 裁剪与投影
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
# 定义你的自定义分箱边界 (请根据你的数据范围修改这些数字)
# 注意：列表必须是从小到大排列
CUSTOM_BINS = [-30_000_000, -100_000, -10, 10, 100_000, 42_000_000] 

CMAP_OBJ = truncate_colormap(CMAP_NAME, CMAP_LOW, CMAP_HIGH)
vals = gdf_city["co2_delta"].to_numpy() if not gdf_city.empty else np.array([])

# 直接使用自定义分箱，不再依赖数据分布计算 quantile
if len(CUSTOM_BINS) >= 2:
    edges = np.array(CUSTOM_BINS)
    n_bins = len(edges) - 1
    
    # 根据分箱数量，从色带中均匀取色
    positions = (np.arange(n_bins) + 0.5) / n_bins
    _colors = [CMAP_OBJ(p) for p in positions]
    
    PLOT_CMAP = ListedColormap(_colors)
    
    # BoundaryNorm 强制将数据映射到这些固定的区间上
    # clip=True 表示超过最大值或低于最小值的数，会被归到两端的颜色里
    PLOT_NORM = BoundaryNorm(edges, PLOT_CMAP.N, clip=True)
    BIN_EDGES = edges
else:
    # 如果没有定义分箱，回退到默认
    PLOT_CMAP = CMAP_OBJ
    PLOT_NORM = None
    BIN_EDGES = None

# ====== 3. 绘图 (Layout参照 v19) ======
print("Plotting...")
fig = plt.figure(figsize=FIGSIZE, dpi=150)

# 布局设定：完全使用 map_co2_merge_v19.py 的参数
gs = GridSpec(2, 3, 
              height_ratios=[5.5, 1], 
              hspace=-0.6,   # 紧凑的负间距
              wspace=-0.35,  
              left=0.25, right=0.85, top=0.95, bottom=0.05)

# --- 上图：全球地图 ---
ax_main = fig.add_subplot(gs[0, :])

# 背景与网格
gdf_ctry.plot(ax=ax_main, facecolor=BG_FACE, edgecolor=BG_EDGE, linewidth=0.2, zorder=0)
graticule = build_graticule(GRID_LON_STEP, GRID_LAT_STEP)
frame_outline = build_map_frame()
graticule.plot(ax=ax_main, color="#bbbbbb", linewidth=0.3, linestyle="--", zorder=0.5)
frame_outline.plot(ax=ax_main, color="black", linewidth=1.0, zorder=5)

# 城市数据
plot_kwargs = dict(column="co2_delta", cmap=PLOT_CMAP, norm=PLOT_NORM, legend=False)
if gdf_city.geom_type.isin(["Point", "MultiPoint"]).all():
    gdf_city.plot(ax=ax_main, markersize=POINT_SIZE, zorder=1, **plot_kwargs)
else:
    gdf_city.plot(ax=ax_main, edgecolor="none", linewidth=EDGE_LW, zorder=1, **plot_kwargs)

# Colorbar (嵌入式，位置同 v19)
if BIN_EDGES is not None:
    # 左下角嵌入
    cax = ax_main.inset_axes([0.10, 0.15, 0.02, 0.35]) 
    sm = ScalarMappable(norm=PLOT_NORM, cmap=PLOT_CMAP)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax, orientation='vertical', spacing='uniform', drawedges=True)
    cbar.set_ticks(BIN_EDGES)
    # 格式化标签：保留合适的小数位（科学计数法或浮点）
    cbar.set_ticklabels([f"{x:.2g}" for x in BIN_EDGES])
    cbar.ax.tick_params(labelsize=10)

# 去除边框与轴标签
ax_main.axis("off")

# 手动添加经纬度标签
lons_for_label = list(range(LON_MIN, LON_MAX + 1, GRID_LON_STEP))
for lon in lons_for_label[1:-1]:
    try:
        x, y = project_point(lon, LAT_MIN + 1e-6)
        ax_main.text(x, y, f"{abs(lon)}°", ha="center", va="top", fontsize=10, color="gray")
    except: pass


# 不使用 tight_layout，完全依赖 GridSpec 手动调整
plt.show()