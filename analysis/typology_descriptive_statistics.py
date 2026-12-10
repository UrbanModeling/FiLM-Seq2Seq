# -*- coding: utf-8 -*-
"""
Created on Mon Nov 10 14:49:57 2025
"""

import pandas as pd

in_path  = r"output/v18/cluster_for_plot_v18.csv"
out_path = r"output/v18/summary_cluster_variable_stats.csv"
cols = ['ua_growth','light_growth','height_std_2015']
stats = ['count','mean','std','min','25%','50%','75%','max']

df = pd.read_csv(in_path)

# ==== Overall ====
overall_desc = df[cols].describe().T  # idx=variable, cols=stats
overall_extra = pd.DataFrame({
    'n_pos': (df[cols] > 0).sum(),
    'n_neg': (df[cols] < 0).sum(),
    'n_zero': (df[cols] == 0).sum()   # ← 新增
})
overall = overall_desc.join(overall_extra)

# ==== By cluster ====
grp = df.groupby('cluster', dropna=False)[cols]

by_cluster_desc = grp.describe().stack(level=0, future_stack=True)  # idx=(cluster, variable), cols=stats

by_cluster_pos = grp.apply(lambda g: (g > 0).sum()).stack().rename('n_pos')  # idx=(cluster, variable)
by_cluster_neg = grp.apply(lambda g: (g < 0).sum()).stack().rename('n_neg')  # idx=(cluster, variable)
by_cluster_zero = grp.apply(lambda g: (g == 0).sum()).stack().rename('n_zero')  # ← 新增
by_cluster_extra = pd.concat([by_cluster_pos, by_cluster_neg, by_cluster_zero], axis=1)  # ← 修改

by_cluster = by_cluster_desc.join(by_cluster_extra)

# ==== 合并 Overall 与各 cluster，并控制列顺序与保留精度 ====
combined = pd.concat([pd.concat({'Overall': overall}), by_cluster])

# 分母用 describe 的非空计数（count）；若为 0 则设为 NA 防止除零
denom = combined['count'].replace(0, pd.NA)

# 计算比例列
props = (
    combined[['n_pos','n_neg','n_zero']].div(denom, axis=0)
           .rename(columns={'n_pos':'prop_pos','n_neg':'prop_neg','n_zero':'prop_zero'})
)

summary = pd.concat([
    combined.reindex(columns=stats).round(3),   # 统计量四舍五入
    combined[['n_pos','n_neg','n_zero']],   # ← 修改
    props.round(3)                     # ← 新增：比例(0-1)
], axis=1)

summary.to_csv(out_path, index_label=['cluster','variable'], encoding='utf-8-sig')
