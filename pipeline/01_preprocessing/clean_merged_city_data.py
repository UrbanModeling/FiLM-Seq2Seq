# -*- coding: utf-8 -*-
"""
Created on Sun Nov 23 21:49:35 2025
"""

import pandas as pd
import numpy as np

# ===== 路径 =====
path_in  = r"data/merged_annex1_v9_sspco2_units.csv"
path_out = r"data/merged_annex1_v9_sspco2_units_fix0.csv"

# ===== 读数 & 预处理 =====
df = pd.read_csv(path_in)

# 确保数值类型
cols = ["co2", "ssp_co2"]
for c in cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# ===== 定义更稳健的“异常 0”修正函数 =====
def fix_zero_series_robust(s: pd.Series,
                           window: int = 3,
                           min_nonzero: int = 3) -> pd.Series:
    """
    对单个城市的一条时间序列：
    - 用局部非零值分布（Q1, Q3, IQR）判断 0 是否异常；
    - 只把“明显偏离局部水平”的 0 置为 NaN，之后再线性插值。
    """
    s = s.astype(float).copy()
    vals = s.to_numpy()
    n = len(vals)
    is_zero = np.isfinite(vals) & (vals == 0.0)
    anom = np.zeros(n, dtype=bool)

    for i in range(n):
        if not is_zero[i]:
            continue

        # 边界年份直接跳过（通常信息不足，不强行改）
        if i == 0 or i == n - 1:
            continue

        # 窗口内邻居（包含前后若干年）
        start = max(0, i - window)
        end   = min(n, i + window + 1)
        neigh = vals[start:end]

        # 只用“非零+非 NaN”的邻居来估计局部分布
        neigh = neigh[(neigh != 0.0) & np.isfinite(neigh)]
        if neigh.size < min_nonzero:
            # 邻居非零值太少，不好判断，跳过
            continue

        q1, q3 = np.percentile(neigh, [25, 75])
        iqr = q3 - q1

        # IQR 很小（比如邻居都差不多），也可以避免“奇怪的边界判断”
        if iqr == 0:
            # 若 q1 本身就接近 0，则说明附近都很小；此时 0 可能是真的
            if q1 > 0:  # 邻居都大于 0，但几乎一样大；0 明显偏离
                anom[i] = True
            continue

        lower = q1 - 1.5 * iqr

        # 如果“正常范围”的下界仍然大于 0，说明 0 已经远小于正常水平
        if lower > 0:
            anom[i] = True

    # 把判定为异常的 0 改为 NaN，再做线性插值
    s[pd.Series(anom, index=s.index)] = np.nan
    s = s.interpolate(method="linear")

    return s

# ===== 按 UID 分组，逐列处理 =====
df = df.sort_values(["UID", "year"])  # 列名不一样的话改这里

for c in cols:
    df[c] = df.groupby("UID")[c].transform(fix_zero_series_robust)

# ===== 导出 =====
df.to_csv(path_out, index=False)
print("Saved to:", path_out)
