# -*- coding: utf-8 -*-
"""
Created on Wed Dec  3 23:54:13 2025
"""

import pandas as pd

# ================= 配置区域 =================
PRED_CSV = r"output/v18/results/results_m95v19_admin1.csv"

# 输出文件名 (修改为反应国家增减排 Top3)
OUT_CSV  = r"output/v18/time_series/scenario_top3_inc_dec_city.csv"

# 筛选参数
SCENARIOS  = ["BAU", "SSP1", "SSP5"]
NEED_YEARS = [2021, 2035, 2036, 2050]

# 必须列 (确保包含 cluster 和 GID_0)
USE_COLS   = ["GID_0", "UID", "city_name", "year", "co2_mu", "scenario", "cluster", "pop", "admin_1"]

# ================= 核心函数 =================
def build_city_panel(df_sub):
    """构建城市面板，索引中保留地理和聚类信息"""
    # 提取需要的列
    cols_needed = ["UID", "year", "co2_mu", "admin_1", "city_name", "GID_0", "cluster"]
    d_all = df_sub[cols_needed].copy()
    
    if d_all.empty: return pd.DataFrame()

    d_all["year"] = pd.to_numeric(d_all["year"], errors="coerce").astype("Int64")
    
    # 透视表: 将所有属性放入 Index 以保留它们
    # Index: UID, GID_0, admin_1, city_name, cluster
    p = d_all[d_all["year"].isin(NEED_YEARS)].pivot_table(
        index=["UID", "GID_0", "admin_1", "city_name", "cluster"], 
        columns="year", 
        values="co2_mu", 
        aggfunc="first"
    )
    
    if p.empty or not all(y in p.columns for y in NEED_YEARS):
        return pd.DataFrame()
    
    # 简单清洗：确保首尾年份有数据
    ok = p[NEED_YEARS].notna().all(axis=1) & (p[2021] != 0) & (p[2050] != 0)
    p = p.loc[ok]
    
    if p.empty: return pd.DataFrame()

    # 重命名列以便访问
    p = p.rename(columns={2021: "c2021", 2035: "c2035", 2036: "c2036", 2050: "c2050"})

    # 计算中间变量用于判断类型
    p["x1"] = (p["c2021"] + p["c2035"]) / 2.0
    p["x2"] = (p["c2036"] + p["c2050"]) / 2.0

    return p

def compute_city_details(panel):
    """
    计算每个城市的具体指标 (Type, Growth Rates)
    不再计算区域占比，专注于自身变化。
    """
    if panel.empty: return None

    # 1. 计算核心变量
    c21, c35 = panel["c2021"], panel["c2035"]
    c36, c50 = panel["c2036"], panel["c2050"]

    r1 = (c35 - c21) / c21
    r2 = (c50 - c36) / c36
    
    total_diff = c50 - c21
    total_pct  = (c50 - c21) / c21

    # 2. 逐行组装结果
    rows = []
    
    # panel.index 此时包含: (UID, GID_0, admin_1, city_name, cluster)
    for idx in panel.index:
        # idx 是一个 tuple
        uid, gid, adm1, city, clust = idx
        
        row = {
            "UID": uid,
            "GID_0": gid,
            "admin_1": adm1,
            "City": city,
            "Cluster": clust,
            "CO2_2021": c21.loc[idx],
            "CO2_2050": c50.loc[idx],
            "R1 (2021-2035)": r1.loc[idx],
            "R2 (2036-2050)": r2.loc[idx],
            "Total_Diff": total_diff.loc[idx],
            "Total_Pct": total_pct.loc[idx]
        }
        
        rows.append(row)

    return pd.DataFrame(rows)

# ================= 主程序 =================

def main():
    print(f"Reading Data from: {PRED_CSV}")
    cols_in_file = pd.read_csv(PRED_CSV, nrows=1).columns
    use_cols_act = [c for c in USE_COLS if c in cols_in_file]
    
    # 读取数据 (不再筛选国家和Admin1)
    df = pd.read_csv(PRED_CSV, usecols=use_cols_act)
    
    # 仅筛选 Scenario
    df = df[df["scenario"].isin(SCENARIOS)]
    
    if df.empty:
        print("Dataframe empty after filtering scenarios.")
        return

    all_results = []
    avail_scenarios = [s for s in SCENARIOS if s in df["scenario"].unique()]

    for scen in avail_scenarios:
        print(f"Processing Scenario: {scen}...")
        df_s = df[df["scenario"] == scen]
        
        # 1. 构建面板 (包含所有城市)
        panel = build_city_panel(df_s)
        
        if panel.empty: 
            print(f"  No valid panel data for {scen}")
            continue

        # 临时计算2050和2021的总差值，用于排序筛选
        panel["Total_Diff_temp"] = panel["c2050"] - panel["c2021"]

        # 2. 按 国家(GID_0) 分组并取增排/减排 Top 3
        # panel.index 包含 level: 'GID_0'
        unique_countries = panel.index.get_level_values("GID_0").unique()
        
        top_cities_indices = []
        
        for country in unique_countries:
            # 提取该国家的数据
            sub_p = panel[panel.index.get_level_values("GID_0") == country]
            
            # 增排前3 (总差值 > 0，降序排列：增加最多)
            sub_inc = sub_p[sub_p["Total_Diff_temp"] > 0]
            top3_inc = sub_inc.sort_values(by="Total_Diff_temp", ascending=False).head(3)
            
            # 减排前3 (总差值 < 0，升序排列：减少最多，即负数越小越靠前)
            sub_dec = sub_p[sub_p["Total_Diff_temp"] < 0]
            top3_dec = sub_dec.sort_values(by="Total_Diff_temp", ascending=True).head(3)
            
            top_cities_indices.extend(top3_inc.index.tolist())
            top_cities_indices.extend(top3_dec.index.tolist())
        
        # 去除辅助列
        panel = panel.drop(columns=["Total_Diff_temp"])

        # 3. 仅保留这些增排/减排 Top 城市的面板数据
        if not top_cities_indices:
            continue
            
        # 使用索引过滤面板
        panel_top = panel.loc[top_cities_indices]
        
        # 4. 计算详细指标
        city_stats = compute_city_details(panel_top)
        
        if city_stats is not None and not city_stats.empty:
            city_stats["scenario"] = scen
            
            # 整理列顺序
            cols_order = [
                "scenario", "GID_0", "admin_1", "City", "Cluster", "UID", 
                "CO2_2021", "CO2_2050", "Total_Diff", "Total_Pct", 
                "R1 (2021-2035)", "R2 (2036-2050)"
            ]
            
            # 确保列存在再排序
            final_cols = [c for c in cols_order if c in city_stats.columns]
            all_results.append(city_stats[final_cols])

    # 导出
    if all_results:
        final_df = pd.concat(all_results, ignore_index=True)
        
        # 对结果进行排序，方便查看: Scenario -> 国家 -> Total_Diff(降序，增排在前，减排在后)
        final_df = final_df.sort_values(
            by=["scenario", "GID_0", "Total_Diff"], 
            ascending=[True, True, False]
        )
        
        final_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
        print(f"\n[Done] Saved {len(final_df)} cities (Top 3 Inc & Dec per country) to:\n{OUT_CSV}")
    else:
        print("No valid city data generated.")

if __name__ == "__main__":
    main()