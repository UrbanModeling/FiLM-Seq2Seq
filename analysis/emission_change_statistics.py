# -*- coding: utf-8 -*-
"""
Created on Tue Jan 27 01:27:36 2026
"""

import pandas as pd

# 1. 假设你已经读取了数据 (参考你脚本中的 df_pred)
df_pred = pd.read_csv(r"output/v19_final/results/m95v19_gp.csv")

# 为了统计准确，建议筛选特定年份和情景（例如 2050 年的 BAU 情景）
# 如果想统计所有记录，则跳过这一步
df_target = df_pred[(df_pred['year'] == 2050) & (df_pred['scenario'] == 'BAU')].copy()

# 2. 计算人均排放 (处理分母为0的情况)
# 只有人口 > 0 的记录才有统计意义
df_target = df_target[df_target['pop'] > 0].copy()
df_target['per_capita'] = df_target['co2_mu'] / df_target['pop']

# 3. 执行统计
count_gt_10 = (df_target['per_capita'] > 10).sum()
count_gt_100 = (df_target['per_capita'] > 500).sum()
count_lt_0 = (df_target['per_capita'] < -500).sum()

# 4. 打印结果
print("-" * 30)
print(f"统计结果 (基于 {df_target['year'].unique()} {df_target['scenario'].unique()}):")
print(f"人均排放 > 10  的数量: {count_gt_10}")
print(f"人均排放 > 100 的数量: {count_gt_100}")
print(f"人均排放 < 0   的数量: {count_lt_0}")
print("-" * 30)

# 如果你想看具体的分布比例
total_count = len(df_target)
print(f"高排放 (>10) 占比: {count_gt_10 / total_count:.2%}")