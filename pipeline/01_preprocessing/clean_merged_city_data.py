# -*- coding: utf-8 -*-
"""
Created on Sun Nov 23 21:49:35 2025
"""

import pandas as pd
import numpy as np

# ===== Paths =====
path_in  = r"data/merged_annex1_v9_sspco2_units.csv"
path_out = r"data/merged_annex1_v9_sspco2_units_fix0.csv"

# ===== Load =====
df = pd.read_csv(path_in)

# Numeric types
cols = ["co2", "ssp_co2"]
for c in cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# ===== Fix anomalous zeros =====
def fix_zero_series_robust(s: pd.Series,
                           window: int = 3,
                           min_nonzero: int = 3) -> pd.Series:
    """
    For one city's time series:
    - judge zeros against the local non-zero distribution (Q1, Q3, IQR);
    - set clearly anomalous zeros to NaN, then interpolate linearly.
    """
    s = s.astype(float).copy()
    vals = s.to_numpy()
    n = len(vals)
    is_zero = np.isfinite(vals) & (vals == 0.0)
    anom = np.zeros(n, dtype=bool)

    for i in range(n):
        if not is_zero[i]:
            continue

        # Skip boundary years
        if i == 0 or i == n - 1:
            continue

        # Neighbours within the window
        start = max(0, i - window)
        end   = min(n, i + window + 1)
        neigh = vals[start:end]

        # Use non-zero, non-NaN neighbours only
        neigh = neigh[(neigh != 0.0) & np.isfinite(neigh)]
        if neigh.size < min_nonzero:
            # Too few neighbours to judge
            continue

        q1, q3 = np.percentile(neigh, [25, 75])
        iqr = q3 - q1

        # Small IQR: neighbours are similar
        if iqr == 0:
            # If q1 is near 0, a zero may be genuine
            if q1 > 0:
                anom[i] = True
            continue

        lower = q1 - 1.5 * iqr

        # Zero is far below the normal range
        if lower > 0:
            anom[i] = True

    # Anomalous zeros -> NaN, then interpolate
    s[pd.Series(anom, index=s.index)] = np.nan
    s = s.interpolate(method="linear")

    return s

# ===== Process each column by UID =====
df = df.sort_values(["UID", "year"])

for c in cols:
    df[c] = df.groupby("UID")[c].transform(fix_zero_series_robust)

# ===== Export =====
df.to_csv(path_out, index=False)
print("Saved to:", path_out)
