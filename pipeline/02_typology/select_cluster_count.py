# -*- coding: utf-8 -*-
"""
Choose k by silhouette score (slog -> standardize -> KMeans).
Scores k = 2..N, reports the best k, saves a CSV and optionally a plot.
"""
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

# ===== Config =====
CSV     = r"data/merged_annex1_v9_sspco2_units.csv"
K_RANGE = range(2, 11)   # k=2..12
PLOT    = True  # plot
OUT_CSV = r"output/v18/silhouette_v4_mean.csv"

def slog(x):
    x = np.asarray(x, float)
    return np.sign(x) * np.log10(np.abs(x) + 1.0)

# ===== Same features as the clustering =====
df = pd.read_csv(CSV, low_memory=False)
need = ['UID', 'year', 'builtup_area', 'light_mean', 'height_std', 'height_mean']
df = df.loc[df['year'].isin([2001, 2015, 2020]), need].copy()

ua = df[df['year'].isin([2001, 2020])].pivot(index='UID', columns='year', values='builtup_area')
lm = df[df['year'].isin([2001, 2020])].pivot(index='UID', columns='year', values='light_mean')
hs = df[df['year'] == 2015].set_index('UID')['height_std']

feat = pd.DataFrame(index=ua.index.union(lm.index).union(hs.index))
feat['ua_growth']        = ua.get(2020) - ua.get(2001)
feat['light_growth']     = lm.get(2020) - lm.get(2001)
feat['height_std_2015']  = hs
feat = feat.replace([np.inf, -np.inf], np.nan).dropna()

X = feat[['ua_growth','light_growth','height_std_2015']].to_numpy()
X_slog = np.column_stack([slog(X[:,0]), slog(X[:,1]), slog(X[:,2])])
Xz = StandardScaler().fit_transform(X_slog)

# ===== Silhouette =====
scores = []
for k in K_RANGE:
    labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(Xz)
    s = silhouette_score(Xz, labels, metric='euclidean')
    scores.append(s)

best_idx = int(np.argmax(scores))
best_k, best_score = list(K_RANGE)[best_idx], float(scores[best_idx])

print(f"[Silhouette] best k = {best_k} (score={best_score:.4f})")
for k, s in zip(K_RANGE, scores):
    print(f"k={k:<2d}  score={s:.4f}")

# ===== Export =====
out_df = pd.DataFrame({"k": list(K_RANGE), "silhouette_score": scores})
out_df["best"] = out_df["k"] == best_k
out_df.to_csv(OUT_CSV, index=False)
print(f"Saved silhouette scores to: {OUT_CSV}")

# Plot
if PLOT:
    plt.figure(figsize=(5,3.2), dpi=160)
    plt.plot(list(K_RANGE), scores, marker='o')
    plt.scatter([best_k], [best_score], s=60, edgecolor='black', zorder=3)
    plt.xlabel('k')
    plt.ylabel('silhouette score')
    plt.title('Silhouette k-search (slog → scale)')
    plt.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.show()
