
import pandas as pd
import numpy as np
from collections import Counter, defaultdict

# ========= I/O =========
PRED_CSV  = r"output/v18/results/results_m95v19.csv"
USE_COLS  = ["GID_0","UID","year","co2_pred","scenario","cluster","pop"]

# ========= 国家清单（按国家输出；cluster 全选）=========
COUNTRIES = [
    'AUS','AUT','BEL','BGR','BLR','CAN','CHE','CYP','CZE','DEU','DNK','ESP','EST','FIN','FRA','GBR','GRC','HRV',
    'HUN','IRL','ISL','ITA','JPN','LIE','LTU','LUX','LVA','MCO','MLT','NLD','NOR','NZL','POL','PRT','ROU','RUS',
    'SVK','SVN','SWE','TUR','UKR','USA'
]

# ========= 区域映射（可根据你的口径替换）=========
WE_WIDE = {'AUT','BEL','FRA','DEU','LIE','LUX','MCO','NLD','CHE'}
NA      = {'USA','CAN'}
REGION_MAP = {}
REGION_MAP.update({c: "Western Europe" for c in WE_WIDE})
REGION_MAP.update({c: "North America" for c in NA})
# 其他未映射国家 → "Other"

# ========= 过滤与显示参数 =========
SCENARIO   = "BAU"              # 可设为 ["BAU","SSP1"] 或 None
NEED_YEARS = [2021, 2035, 2036, 2050]
EPS_GROW   = 0.0                # >EPS_GROW 记为 up，<-EPS_GROW 记为 down，其他记为 flat
EPS_DEN    = 1e-9               # 百分比/人均分母的极小值，避免除零
SIG_N      = 3                  # 打印显示 3 位有效数字
pd.options.display.float_format = lambda x: f"{x:.{SIG_N}g}"

# ========= 工具 =========
def sgn(v, eps=0.0):
    if v >  eps: return "up"
    if v < -eps: return "down"
    return "flat"

def build_city_panel(df_sub):
    """
    生成城市层面的宽表：
      - c2021, c2035, c2036, c2050：端点年 CO2
      - x1, x2：2021–2035 / 2036–2050 两段 CO2 均值
      - p2050：2050 年人口
    仅保留四年都有 co2_pred 且 2021/2036 != 0，且能算出 x1/x2 的城市；
    返回 DataFrame(index=UID)
    """
    # 用全部年份计算时间段均值
    d_all = df_sub[["UID", "year", "co2_pred", "pop"]].copy()
    if d_all.empty:
        return pd.DataFrame(index=[])

    d_all["year"] = pd.to_numeric(d_all["year"], errors="coerce").astype("Int64")
    d_all = d_all.dropna(subset=["year", "co2_pred"])
    if d_all.empty:
        return pd.DataFrame(index=[])

    # 端点年
    d_end = d_all[d_all["year"].isin(NEED_YEARS)].copy()
    if d_end.empty:
        return pd.DataFrame(index=[])

    p_co2 = d_end.pivot_table(index="UID", columns="year",
                              values="co2_pred", aggfunc="first")
    # 必须 4 个年份都有
    for y in NEED_YEARS:
        if y not in p_co2.columns:
            return pd.DataFrame(index=[])

    ok = p_co2[NEED_YEARS].notna().all(axis=1) & (p_co2[2021] != 0) & (p_co2[2036] != 0)
    p_co2 = p_co2.loc[ok]
    if p_co2.empty:
        return pd.DataFrame(index=[])

    p_co2 = p_co2.rename(columns={
        2021: "c2021",
        2035: "c2035",
        2036: "c2036",
        2050: "c2050",
    })

    # 时间段均值：X1, X2
    d1 = d_all[(d_all["year"] >= 2021) & (d_all["year"] <= 2035)]
    d2 = d_all[(d_all["year"] >= 2036) & (d_all["year"] <= 2050)]

    x1 = d1.groupby("UID")["co2_pred"].mean()
    x2 = d2.groupby("UID")["co2_pred"].mean()

    idx = p_co2.index.intersection(x1.index).intersection(x2.index)
    if idx.empty:
        return pd.DataFrame(index=[])

    p_co2 = p_co2.loc[idx].copy()
    p_co2["x1"] = x1.loc[idx]
    p_co2["x2"] = x2.loc[idx]

    # 人口 2050
    if "pop" in d_all.columns:
        p_pop = d_all[d_all["year"] == 2050].pivot_table(
            index="UID", columns="year", values="pop", aggfunc="first"
        )
        s_pop = p_pop.get(2050)
        p_co2["p2050"] = s_pop.reindex(p_co2.index) if s_pop is not None else np.nan
    else:
        p_co2["p2050"] = np.nan

    return p_co2

def compute_metrics(panel):
    """
    给定城市面板（每行一城），返回聚合指标（dict）
    - 城市类型（4 类）：基于 X1→X2 (mean CO2) 与 Y1→Y2 (growth rate) 的 up/down
    - flat 单独统计：X_flat / Y_flat / XY_flat_both
    - 2050==0 / 2050<0 数量/占比
    - 2050 CO2 平均/方差/总量/中位数
    - 3 段减排量与减排百分比（全国聚合口径）
    - 2050 人均 CO2 平均/方差/中位数
    """
    out = {}
    if panel.empty:
        return None

    # —— 两段增长率：Y1, Y2 ——（2021 & 2036 作为分母，之前已确保不为 0）
    r1 = (panel["c2035"] - panel["c2021"]) / panel["c2021"]   # 2021→2035
    r2 = (panel["c2050"] - panel["c2036"]) / panel["c2036"]   # 2036→2050

    # —— X/Y 方向变化 —— 
    dx = panel["x2"] - panel["x1"]   # X: 均值排放变化
    dy = r2 - r1                     # Y: 增长率变化

    cnt = Counter()

    # flat 相关
    x_flat = 0
    y_flat = 0
    xy_flat_both = 0

    for uid in panel.index:
        sdx = sgn(dx.loc[uid], EPS_GROW)   # "up" / "down" / "flat"
        sdy = sgn(dy.loc[uid], EPS_GROW)

        if sdx == "flat":
            x_flat += 1
        if sdy == "flat":
            y_flat += 1
        if (sdx == "flat") and (sdy == "flat"):
            xy_flat_both += 1

        # 4 类型只统计 up/down，flat 不并入任何一类
        if (sdx != "flat") and (sdy != "flat"):
            cnt[(sdx, sdy)] += 1

    N = len(panel)
    out["N"] = N

    # —— 4 类城市类型：↑↑、↑↓、↓↑、↓↓ —— 
    mapping = {
        ("up",   "up"):   "↑↑",
        ("up",   "down"): "↑↓",
        ("down", "up"):   "↓↑",
        ("down", "down"): "↓↓",
    }
    for (t1, t2), label in mapping.items():
        c = cnt[(t1, t2)]
        out[f"{label}_count"] = c
        out[f"{label}_pct"]   = 100.0 * c / N if N else 0.0

    # —— flat 单独统计 —— 
    out["X_flat_count"] = x_flat
    out["X_flat_pct"]   = 100.0 * x_flat / N if N else 0.0

    out["Y_flat_count"] = y_flat
    out["Y_flat_pct"]   = 100.0 * y_flat / N if N else 0.0

    out["XY_flat_both_count"] = xy_flat_both
    out["XY_flat_both_pct"]   = 100.0 * xy_flat_both / N if N else 0.0

    # —— 2021→2050 有减排的城市数/比例（端点比较）——
    red_mask = panel["c2050"] < panel["c2021"]
    out["city_red_2021_2050_count"] = int(red_mask.sum())
    out["city_red_2021_2050_pct"]   = 100.0 * red_mask.mean() if len(panel) else 0.0    

    # —— 2050 ==0 / <0 ——（按城市计数）
    eq0 = int((panel["c2050"] == 0).sum())
    lt0 = int((panel["c2050"] < 0).sum())
    out["2050==0_count"] = eq0
    out["2050==0_pct"]   = 100.0 * eq0 / N if N else 0.0
    out["2050<0_count"]  = lt0
    out["2050<0_pct"]    = 100.0 * lt0 / N if N else 0.0

    # —— 2050 CO2 平均、方差（总体方差 ddof=0）——
    out["co2_2050_mean"]   = float(panel["c2050"].mean())
    out["co2_2050_var"]    = float(panel["c2050"].var(ddof=0))
    out["co2_2050_sum"]    = float(panel["c2050"].sum())      # 2050 总量（各城市求和）
    out["co2_2050_median"] = float(panel["c2050"].median())   # 2050 中位数（以城市为单位）

    # —— 聚合减排（全国口径）——
    s21 = float(panel["c2021"].sum())
    s35 = float(panel["c2035"].sum())
    s36 = float(panel["c2036"].sum())
    s50 = float(panel["c2050"].sum())

    # 2021→2050
    red_21_50 = s21 - s50
    pct_21_50 = 100.0 * red_21_50 / max(s21, EPS_DEN)
    out["red_2021_2050"]      = red_21_50
    out["red_2021_2050_pct"]  = pct_21_50

    # 2036→2050
    red_36_50 = s36 - s50
    pct_36_50 = 100.0 * red_36_50 / max(s36, EPS_DEN)
    out["red_2036_2050"]      = red_36_50
    out["red_2036_2050_pct"]  = pct_36_50

    # 2021→2035
    red_21_35 = s21 - s35
    pct_21_35 = 100.0 * red_21_35 / max(s21, EPS_DEN)
    out["red_2021_2035"]      = red_21_35
    out["red_2021_2035_pct"]  = pct_21_35

    # —— 2050 人均 CO2（三个口径：不加权均值/方差/中位数）——
    p2050_raw = panel["p2050"]
    if p2050_raw.notna().any():
        m = p2050_raw > 0                       # 只保留人口>0
        p2050 = (p2050_raw[m])
        c2050 = (panel.loc[m, "c2050"])
    
        if len(p2050) == 0:
            out["pc_co2_2050_mean"]   = np.nan
            out["pc_co2_2050_var"]    = np.nan
            out["pc_co2_2050_median"] = np.nan
        else:
            pc_vals = c2050 / p2050
            out["pc_co2_2050_mean"]   = float(pc_vals.mean())
            out["pc_co2_2050_var"]    = float(pc_vals.var(ddof=0))
            out["pc_co2_2050_median"] = float(pc_vals.median())
    else:
        out["pc_co2_2050_mean"]   = np.nan
        out["pc_co2_2050_var"]    = np.nan
        out["pc_co2_2050_median"] = np.nan

    return out

def main():
    # —— 读取预测表（全选 cluster）——
    first_cols = pd.read_csv(PRED_CSV, nrows=1).columns
    df = pd.read_csv(PRED_CSV, usecols=[c for c in USE_COLS if c in first_cols])
    df = df[df["GID_0"].isin(COUNTRIES)].copy()

    if SCENARIO is not None:
        if isinstance(SCENARIO, (list, tuple, set)):
            df = df[df["scenario"].isin(SCENARIO)]
        else:
            df = df[df["scenario"] == SCENARIO]

    if df.empty:
        raise SystemExit("筛选后无数据，请检查 COUNTRIES/SCENARIO。")

    # —— 按国家统计 —— 
    rows_country = []
    for c in COUNTRIES:
        g = df[df["GID_0"] == c]
        panel = build_city_panel(g)
        if panel.empty:
            continue
        met = compute_metrics(panel)
        if met is None:
            continue
        met["GID_0"] = c
        rows_country.append(met)

    if not rows_country:
        raise SystemExit("无有效国家（缺必要年份或 2021/2036 为 0，或无法计算两段均值）。")

    out_country = pd.DataFrame(rows_country).set_index("GID_0").sort_index()

    # —— 按区域统计（把国家映射到区域后，重新在城市级合并计算，保持口径一致）——
    df["Region"] = df["GID_0"].map(lambda cc: REGION_MAP.get(cc, "Other"))
    rows_region = []
    for region, g in df.groupby("Region"):
        panel = build_city_panel(g)
        if panel.empty:
            continue
        met = compute_metrics(panel)
        if met is None:
            continue
        met["Region"] = region
        rows_region.append(met)

    out_region = pd.DataFrame(rows_region).set_index("Region").sort_index()

    print("\n[按国家统计 | 3位有效数字显示]")
    pd.options.display.width = 240
    print(out_country)

    print("\n[按区域统计 | 3位有效数字显示]")
    print(out_region)

    # —— 导出 —— 
    out_country.to_csv( fr"output/v18/time_series/by_country_{SCENARIO}.csv",float_format='%.3f', encoding="utf-8-sig")
#    out_region.to_csv( fr"output/v18/time_series/by_region_{SCENARIO}.csv", float_format='%.3f', encoding="utf-8-sig")

if __name__ == "__main__":
    main()
