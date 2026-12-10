# -*- coding: utf-8 -*-
"""
Created on Tue Nov 11 15:58:29 2025
"""

import os
import pandas as pd

# 输入
CSV_LEFT  = r"output/v17_fi_ablation/summary/all_ablation_feature_v17.csv"
CSV_RIGHT = r"output/v17_fi_permimp/summary/all_permimp_feature_v17.csv"
OUT_DIR   = r"output/v17/corr"
os.makedirs(OUT_DIR, exist_ok=True)

def pick_metric(df):
    m = "rel_increase_mean"          # ← 改成你要的列名
    return m    

def summarize_by_feature(csv_path, label):
    df = pd.read_csv(csv_path)

    # 保障 feature 列存在（大小写容错）
    if "feature" not in df.columns:
        alts = [c for c in df.columns if c.lower() == "feature"]
        if not alts:
            raise ValueError(f"{label}: 缺少 feature 列")
        df = df.rename(columns={alts[0]: "feature"})

    m = pick_metric(df)
    df[m] = pd.to_numeric(df[m], errors="coerce")
    df = df.dropna(subset=[m]).copy()
    df["feature"] = df["feature"].astype(str)

    g = df.groupby("feature", dropna=False)[m]

    stats = pd.DataFrame({
        "count":      g.size(),
        "mean":       g.mean(),
        "median":     g.median(),
        "std":        g.std(ddof=1),
        "min":        g.min(),
        "p25":        g.quantile(0.25),
        "p75":        g.quantile(0.75),
        "max":        g.max(),
        "pos_share":  g.apply(lambda s: (s > 0).mean()),
        "neg_share":  g.apply(lambda s: (s < 0).mean()),
        "zero_share": g.apply(lambda s: (s == 0).mean()),
        "abs_median": g.apply(lambda s: s.abs().median()),
    }).sort_values("mean", ascending=False)

    out = os.path.join(OUT_DIR, f"{label}_feature_stats.csv")
    stats.to_csv(out, float_format="%.3f")
    print(f"[Saved] {out} (metric={m})")

# 分别按 feature 统计（不做配对）
summarize_by_feature(CSV_LEFT,  "ablation")
summarize_by_feature(CSV_RIGHT, "permimp")
print("Done:", OUT_DIR)



