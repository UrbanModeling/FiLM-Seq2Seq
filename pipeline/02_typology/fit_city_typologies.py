# -*- coding: utf-8 -*-
"""
Clustering (exports CSV for plotting)
- Input: city panel CSV (UID, year, pop, light_mean, height_std, ...)
- Output: features and cluster label per UID
Features:
  ua_growth        = pop(2020) - pop(2001)
  light_growth     = light_mean(2020) - light_mean(2001)
  height_std_2015  = height_std(2015)
Clustering:
    signed log (slog) -> standardize -> KMeans
"""
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

# ======= Parameters =======
CSV_IN  = r"data/merged_annex1_v9_sspco2_units.csv"
OUT_CSV = r"output/v18/cluster_for_plot_v18.csv"
K = 5
RANDOM_STATE = 0

# ======= Signed log =======
def slog(x):
    x = np.asarray(x, float)
    return np.sign(x) * np.log10(np.abs(x) + 1.0)

# ======= Load and build features =======
need = ['UID', 'year', 'builtup_area', 'light_mean', 'height_std']
df = pd.read_csv(CSV_IN, low_memory=False)[need].copy()
df = df[df['year'].isin([2001, 2015, 2020])]

ua = df[df['year'].isin([2001, 2020])].pivot(index='UID', columns='year', values='builtup_area')
lm = df[df['year'].isin([2001, 2020])].pivot(index='UID', columns='year', values='light_mean')
hs = df[df['year'] == 2015].set_index('UID')['height_std']

feat = pd.DataFrame(index=ua.index.union(lm.index).union(hs.index))
feat['ua_growth']        = ua.get(2020) - ua.get(2001)
feat['light_growth']     = lm.get(2020) - lm.get(2001)
feat['height_std_2015']  = hs

feat = feat.replace([np.inf, -np.inf], np.nan).dropna()

# ======= Cluster: slog -> standardize -> KMeans =======
X_raw  = feat[['ua_growth','light_growth','height_std_2015']].to_numpy()
X_slog = np.column_stack([slog(X_raw[:,0]), slog(X_raw[:,1]), slog(X_raw[:,2])])
Xz     = StandardScaler().fit_transform(X_slog)

km = KMeans(n_clusters=K, n_init=10, random_state=RANDOM_STATE)
labels = km.fit_predict(Xz)

# ======= Export (raw values + labels) =======
out = feat.copy()
out['cluster'] = labels.astype(int)
out.reset_index(names='UID', inplace=True)

os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
out.to_csv(OUT_CSV, index=False, encoding='utf-8-sig')

print(f"[OK] Saved: {OUT_CSV}")
print(out.head(5))
