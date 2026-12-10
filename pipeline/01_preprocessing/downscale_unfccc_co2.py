# -*- coding: utf-8 -*-
"""
Created on Wed Nov 26 11:43:00 2025
"""

import pandas as pd
import numpy as np

# ================= 配置路径 =================
CITY_DATA_PATH    = r"data/merged_annex1_v9_sspco2_units_cluster.csv"
NATIONAL_CO2_PATH = r"data/raw/Annex1_co2_exclude.csv"
SSP_CO2_PATH      = r"data/raw/ssp_co2.csv"
OUTPUT_PATH       = r"data/merged_annex1_v9_sspco2_units_cluster_fix0.csv"

# ================= 1. 读取数据并记录原始列 =================
print("Step 1: 读取数据...")
df = pd.read_csv(CITY_DATA_PATH)

# 记录原始列名，用于最后筛选输出，避免使用 drop
original_cols = df.columns.tolist()

# 数据类型转换
df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
df["light_sum"] = pd.to_numeric(df["light_sum"], errors="coerce")

# 排序 (插值需要)
if "UID" in df.columns:
    df = df.sort_values(by=["UID", "year"])
    
# ================= 2. 夜间灯光清洗 (插值) =================
print("Step 2: 夜间灯光插值处理...")
# 0 -> NaN -> 插值 -> 0 (仅填充中间的0)
df["light_sum"] = df["light_sum"].replace(0, np.nan)
df["light_sum"] = df.groupby("UID")["light_sum"].transform(
    lambda x: x.interpolate(method="linear")
)
df["light_sum"] = df["light_sum"].fillna(0)

# ================= 3. 计算 co2 (国家级降维) =================
print("Step 3: 计算国家级降维 (co2)...")

# 3.1 准备国家数据 (宽表转长表)
df_nat = pd.read_csv(NATIONAL_CO2_PATH)
year_cols = [str(y) for y in range(2001, 2021)]
# 只取需要的列融合
df_nat_long = df_nat[['GID_0'] + year_cols].melt(
    id_vars=['GID_0'], 
    value_vars=year_cols, 
    var_name='year', 
    value_name='nat_co2_kt'
)
df_nat_long['year'] = df_nat_long['year'].astype(int)

# 3.2 合并 (这会引入 nat_co2_kt 列)
df = df.merge(df_nat_long, on=['GID_0', 'year'], how='left')

# 3.3 计算分母和结果
# 这里的 nat_light_total 是中间变量，作为一个新列存在也没关系，最后不选它就行
df['nat_light_total'] = df.groupby(['GID_0', 'year'])['light_sum'].transform('sum')

df['co2_new'] = 0.0
mask_nat = (df['nat_light_total'] > 0) & (df['nat_co2_kt'].notna())
# 计算：占比 * (kt -> t)
df.loc[mask_nat, 'co2_new'] = (
    (df.loc[mask_nat, 'light_sum'] / df.loc[mask_nat, 'nat_light_total']) * (df.loc[mask_nat, 'nat_co2_kt'] * 1000)
)

# ================= 4. 计算 ssp_co2 (全球级降维) =================
print("Step 4: 计算全球级降维 (ssp_co2)...")

# 4.1 准备 SSP 数据
ssp = pd.read_csv(SSP_CO2_PATH, usecols=["year", "ssp2_co2"])
ssp["year"] = pd.to_numeric(ssp["year"], errors="coerce")
ssp["ssp2_co2"] = pd.to_numeric(ssp["ssp2_co2"], errors="coerce")
ssp = ssp.dropna(subset=["year", "ssp2_co2"]).set_index("year").sort_index()

# 插值 SSP 年份
target_years = range(2001, 2021)
ssp = ssp.reindex(ssp.index.union(target_years)).interpolate(method="linear", limit_direction="both")
ssp = ssp.loc[target_years].reset_index().rename(columns={"index": "year"})
ssp["ssp_co2_t"] = ssp["ssp2_co2"] * 1_000_000.0  # Mt -> t

# 4.2 合并 (这会引入 ssp_co2_t 等列)
df = df.merge(ssp[["year", "ssp_co2_t"]], on="year", how="left")

# 4.3 计算分母和结果
df['global_light_total'] = df.groupby('year')['light_sum'].transform('sum')

df['ssp_co2_new'] = 0.0
mask_ssp = (df['global_light_total'] > 0) & (df['ssp_co2_t'].notna())
# 计算：占比 * t
df.loc[mask_ssp, 'ssp_co2_new'] = (
    (df.loc[mask_ssp, 'light_sum'] / df.loc[mask_ssp, 'global_light_total']) * df.loc[mask_ssp, 'ssp_co2_t']
)

# ================= 5. 输出 (筛选列) =================
print("Step 5: 导出数据...")

# 核心逻辑：只保留 [原始列] + [新计算的 co2] + [新计算的 ssp_co2]
final_columns = original_cols + ['co2_new', 'ssp_co2_new']

df_final = df[final_columns]

df_final.to_csv(OUTPUT_PATH, index=False)
print(f"处理完成！已保存至: {OUTPUT_PATH}")