import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import math

# —— 显示样式 ——
plt.rcParams.update({
    'font.family': 'Arial',
    'axes.labelsize': 9,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
})

# —— 配色 (新增) ——
SCEN_COLORS = {
    "SSP5":  "#9e3d3d",  # 暗红棕
    "BAU":   "#3b6a8f",  # 暗蓝
    "SSP1":  "#5b8c4d",  # 暗绿
}
HIST_COLOR = "#4d4d4d"

# —— 路径与参数 ——
HIST_CSV_PATH = r"data/merged_annex1_v9_sspco2_units_cluster.csv"
CSV_PATH      = r"output/v18_co2mc_v4/city/annexI_cities_scen_v17_mc_stats_cluster.csv"

HIST_YEAR_START, HIST_YEAR_END = 2001, 2020
TAR_HIST  = 'co2'
TAR_PRED  = 'co2_mu'
SCENARIOS = ['BAU', 'SSP1', 'SSP5']

# 多国清单（2 列排版）
COUNTRIES = ['USA', 'RUS', 'JPN', 'TUR', 'CAN']

# —— 读取数据 ——
df_pred = pd.read_csv(CSV_PATH)
df_hist = pd.read_csv(HIST_CSV_PATH)

# —— 时间与情景筛选（不按 cluster） ——
if 'year' in df_hist.columns:
    df_hist = df_hist[(df_hist['year'] >= HIST_YEAR_START) & (df_hist['year'] <= HIST_YEAR_END)]
if 'scenario' in df_pred.columns:
    df_pred = df_pred[df_pred['scenario'].isin(SCENARIOS)]

# —— 子图：按国家，2 列 ——
cols = 1
rows = math.ceil(len(COUNTRIES) / cols)
fig, axes = plt.subplots(rows, cols, figsize=(4, 8), sharex=True, sharey=False)
axes = axes.flatten()

for ax, gid in zip(axes, COUNTRIES):
    pred_c = df_pred[df_pred.get('GID_0') == gid]
    hist_c = df_hist[df_hist.get('GID_0') == gid]

    # --- 修改部分开始：预测绘图 ---
    if {'year', 'scenario', TAR_PRED}.issubset(pred_c.columns):
        for scen, g in pred_c.groupby('scenario'):
            # 准备聚合字段：均值 + 上下界
            agg_cols = [TAR_PRED]
            if 'co2_q05' in g.columns: agg_cols.append('co2_q05')
            if 'co2_q95' in g.columns: agg_cols.append('co2_q95')
            
            # 聚合求和
            nat = g.groupby('year', as_index=False)[agg_cols].sum()
            
            color = SCEN_COLORS.get(scen, None)
            
            # 绘制线条
            line, = ax.plot(
                nat['year'], nat[TAR_PRED], 
                label=scen, 
                linewidth=1, 
                linestyle=(0, (7, 5)), # Errorline 风格虚线
                color=color
            )
            
            # 绘制误差带 fill_between
            if 'co2_q05' in nat.columns and 'co2_q95' in nat.columns:
                ax.fill_between(
                    nat['year'], 
                    nat['co2_q05'], 
                    nat['co2_q95'], 
                    color=line.get_color(), 
                    alpha=0.7, # 设置透明度
                    linewidth=0
                )
                
    # --- 修改部分开始：历史绘图 ---
    if {'year', TAR_HIST}.issubset(hist_c.columns):
        nat_h = hist_c.groupby('year', as_index=False)[TAR_HIST].sum()
        ax.plot(
            nat_h['year'], nat_h[TAR_HIST], 
            label='History', 
            color=HIST_COLOR, # 使用指定灰色
            linewidth=1
        )

    ax.axvline(HIST_YEAR_END + 0.5, ls='--', lw=0.8, color='gray', alpha=0.9)
    ax.text(0.83, 0.98, gid, transform=ax.transAxes, ha="left", va="top", fontsize=10)

    # y 轴不共享：各自刻度/科学计数
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    sci = ScalarFormatter(useMathText=True); sci.set_scientific(True); sci.set_powerlimits((0, 0))
    ax.yaxis.set_major_formatter(sci)

    ax.grid(True, linestyle='--', linewidth=0.5, alpha=0.5)
    for s in ax.spines.values():
        s.set_visible(True); s.set_color('black'); s.set_linewidth(0.5)

# 关闭多余子图（若 COUNTRIES 数量非偶数）
for ax in axes[len(COUNTRIES):]:
    ax.axis('off')

# 统一刻度/标签与图例
for ax in axes:
    ax.set_xticks([2001, 2020, 2036, 2050])
    ax.yaxis.set_major_locator(MaxNLocator(nbins=2, integer=True))
    y0, y1 = ax.get_ylim()
    ax.set_ylim(y0, y1 + (y1 - y0) * 0.15)  # 顶部多出15%
fig.supxlabel("")
fig.supylabel("Total CO2 Emissions", fontsize=9)

plt.tight_layout(rect=[-0.04, 0, 1, 0.98]) #左下右上
plt.show()
