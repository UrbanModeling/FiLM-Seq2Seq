# -*- coding: utf-8 -*-
"""
Created on Wed Mar  5 2025
Target: 根据 UID, year, scenario 合并 POP 和 GDP 到行政区划表 (m95v19_admin1)
"""

import pandas as pd
import os

# ----------------------------
# 1. 设置文件路径
# ----------------------------
# 基础表 (Target)
target_file = r"output/v19_final/results/m95v19_admin1.csv"
# 数据源表 (Source)
source_file = r"output/v19_final/results/m101fv191.csv"
# 输出文件 (可以覆盖或另存为 v9.7/new)
output_file = r"output/v19_final/results/m95v19_gp.csv"

# ----------------------------
# 2. 读取数据
# ----------------------------
print("正在读取 CSV 文件...")
df_target = pd.read_csv(target_file)
df_source = pd.read_csv(source_file)

# ----------------------------
# 3. 预处理：统一列名与清理
# ----------------------------
# 统一源表的列名为小写，确保匹配
rename_dict = {}
if 'GDP' in df_source.columns: rename_dict['GDP'] = 'gdp'
if 'POP' in df_source.columns: rename_dict['POP'] = 'pop'
if rename_dict:
    df_source = df_source.rename(columns=rename_dict)

# 删除目标表中已有的旧 pop 和 gdp 列，防止合并后产生重复后缀 (_x, _y)
cols_to_drop = [c for c in ['pop', 'gdp'] if c in df_target.columns]
if cols_to_drop:
    print(f"删除目标表中的旧列: {cols_to_drop}")
    df_target = df_target.drop(columns=cols_to_drop)

# ----------------------------
# 4. 执行多键合并 (UID, year, scenario)
# ----------------------------
print(f"正在基于 [UID, year, scenario] 进行合并...")

# 仅从源表中提取必要的列进行合并
# 这里的 keys 包括了 scenario，确保不同情景下的数值能对应上
df_merged = pd.merge(
    df_target,
    df_source[['UID', 'year', 'scenario', 'pop', 'gdp']],
    on=['UID', 'year', 'scenario'],
    how='left'
)

# ----------------------------
# 5. 保存结果
# ----------------------------
print(f"正在保存结果至: {output_file}")
df_merged.to_csv(output_file, index=False, float_format="%.8f")

print("\n--- 处理完成 ---")
print(f"最终行数: {len(df_merged)}")
print(f"当前列名: {list(df_merged.columns)}")

# 简单检查：统计合并后 pop 的空值情况
nan_count = df_merged['gdp'].isna().sum()
if nan_count > 0:
    print(f"注意：合并后有 {nan_count} 行数据的 gdp 为空，请检查 UID/year/scenario 是否完全匹配。")