# -*- coding: utf-8 -*-
"""
Created on Wed Oct  8 17:04:15 2025
"""

import pandas as pd

p_cluster = r"output/v18/cluster_for_plot_v18.csv"
p_base    = r"output/v18_co2mc_v4/city/annexI_cities_scen_v17_mc_stats.csv"
p_out     = r"output/v18_co2mc_v4/city/annexI_cities_scen_v17_mc_stats_cluster.csv"

# 读取并清洗（保证UID唯一）
clu = pd.read_csv(p_cluster, usecols=["UID", "cluster"])
base = pd.read_csv(p_base)

merged = base.merge(clu, on="UID", how="left", validate="m:1")
merged.to_csv(p_out, index=False)

# （可选）快速查看合并到的非空数量
print("merged cluster non-null:", merged["cluster"].notna().sum())
