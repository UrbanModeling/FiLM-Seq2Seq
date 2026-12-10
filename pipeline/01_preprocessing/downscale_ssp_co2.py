# -*- coding: utf-8 -*-
"""
Created on Wed Nov 26 11:33:37 2025
"""

import pandas as pd
import numpy as np

# ================= 配置路径 =================
SSP_PATH  = r"data/raw/ssp_co2.csv"  # year, ssp2_co2 (Mt)
V9_PATH   = r"data/merged_annex1_v9.csv"
OUT_PATH  = r"data/merged_annex1_v9_sspco2.csv"

# ================= 1. 处理全球 SSP2 CO2 数据 =================
print("正在读取并处理 SSP 数据...")
ssp = pd.read_csv(SSP_PATH, usecols=["year", "ssp2_co2"])
ssp["year"] = pd.to_numeric(ssp["year"], errors="coerce")
ssp["ssp2_co2"] = pd.to_numeric(ssp["ssp2_co2"], errors="coerce")

# 清洗并设置索引
ssp = ssp.dropna(subset=["year", "ssp2_co2"]).set_index("year").sort_index()

# 插值到 2001-2020 年
target_years = range(2001, 2021)
ssp = ssp.reindex(ssp.index.union(target_years)).interpolate(method="linear", limit_direction="both")
ssp = ssp.loc[target_years].reset_index().rename(columns={"index": "year"})

# 【单位转换】 Mt -> t
ssp["ssp2_co2_t"] = ssp["ssp2_co2"] * 1_000_000.0 

# ================= 2. 读取 V9 并在降维前进行插值 =================
print("正在读取城市数据并进行插值处理...")
df = pd.read_csv(V9_PATH)
df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
df["light_sum"] = pd.to_numeric(df["light_sum"], errors="coerce")

# 确保按照城市和年份排序，保证插值逻辑正确
if "UID" in df.columns:
    df = df.sort_values(by=["UID", "year"])
else:
    print("警告：未找到 UID 列，插值可能不准确（假设数据已按城市排序）")

# --- 插值逻辑开始 ---
# 1. 将 0 视为缺失值 (NaN)
df["light_sum"] = df["light_sum"].replace(0, np.nan)

# 2. 按城市分组进行线性插值
# 注意：interpolate 默认不会填充序列两端的 NaN，这符合"不包括首尾年"的要求
df["light_sum"] = df.groupby("UID")["light_sum"].transform(
    lambda x: x.interpolate(method="linear")
)

# 3. 将剩余的 NaN (即原本就在首尾的 0) 重新填回 0
df["light_sum"] = df["light_sum"].fillna(0)
# --- 插值逻辑结束 ---

# ================= 3. 使用处理后的 light_sum 进行降维 =================
print("正在计算城市 SSP CO2 (t)...")

# 筛选出 2001-2020 的数据用于计算权重
mask_years = df["year"].isin(target_years)

# 计算每年的全球灯光总和 (分母)
# 使用 transform 将年度总和直接映射回每一行
# 注意：这里只计算 mask_years 范围内的年份总和，避免脏数据干扰
df.loc[mask_years, "global_year_light_sum"] = df.loc[mask_years].groupby("year")["light_sum"].transform("sum")

# 将 SSP 数据合并进主表
df = df.merge(ssp[["year", "ssp2_co2_t", "ssp2_co2"]], on="year", how="left")

# 初始化 ssp_co2 列
df["ssp_co2"] = 0.0

# 计算分配
# 逻辑：(城市灯光 / 全球该年总灯光) * 全球该年总CO2(t)
# 处理分母为0的情况
valid_calc_mask = mask_years & (df["global_year_light_sum"] > 0)

df.loc[valid_calc_mask, "ssp_co2"] = (
    (df.loc[valid_calc_mask, "light_sum"] / df.loc[valid_calc_mask, "global_year_light_sum"]) * df.loc[valid_calc_mask, "ssp2_co2_t"]
)

# 重命名 ssp2_co2 为 ssp_co2_total (保留原始 Mt 单位用于参考)
df = df.rename(columns={"ssp2_co2": "ssp_co2_total_mt"})

# ================= 4. 清理与导出 =================
# 删除中间计算过程产生的辅助列，保持文件整洁
cols_to_drop = ["global_year_light_sum", "ssp2_co2_t"]
df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])

print(f"正在保存数据到: {OUT_PATH}")
df.to_csv(OUT_PATH, index=False, float_format="%.4f")
print("处理完成！")