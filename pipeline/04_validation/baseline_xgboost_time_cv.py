"""
XGBoost (MultiOutput) + 5-Fold Time-based CV
- Replaces LSTM/FiLM with Gradient Boosting Trees.
- Flattens historical sequences into a 1D feature vector per sample.
- Uses MultiOutputRegressor to predict 4 future steps simultaneously.
- No PyTorch dependency.

Created: 2025-12-09 (JST)
"""

import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.multioutput import MultiOutputRegressor
from xgboost import XGBRegressor

from pathlib import Path

# === Paths ===
# Uses the full dataset at data/raw/ if present, otherwise the bundled sample.
REPO_ROOT = Path(__file__).resolve().parents[2]
def _pick(full, sample):
    full = REPO_ROOT / "data" / "raw" / full
    return full if full.exists() else REPO_ROOT / "data" / "sample" / sample
CITY_DATA_PATH = _pick("city_data.csv", "city_sample.csv")

# === Configuration ===

# Countries to run
COUNTRY_CODES  = [
                  'AUS', 'AUT', 'BEL', 'BGR', 'BLR', 'CAN', 'CHE', 'CYP', 'CZE',
                  'DEU', 'DNK', 'ESP', 'EST', 'FIN', 'FRA', 'GBR', 'GRC', 'HRV',
                  'HUN', 'IRL', 'ISL', 'ITA', 'JPN', 'LIE', 'LTU', 'LUX', 'LVA',
                  'MCO', 'MLT', 'NLD', 'NOR', 'NZL', 'POL', 'PRT', 'ROU', 'RUS',
                  'SVK', 'SVN', 'SWE', 'TUR', 'UKR', 'USA'
                  ]

HIST_START, HIST_END     = 2001, 2020

# Variables to use
VARIABLES      = ['gdp', 'pop', 'builtup_area', 'cropland_area', 'forest_area', 'ssp_co2']

SEQ_LEN        = 12            # Input: Past 12 years
PRED_LEN_TRAIN = 4             # Output: Future 4 years

# XGBoost Hyperparameters
XGB_PARAMS = {
    'n_estimators': 500,
    'max_depth': 6,
    'learning_rate': 0.05,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'n_jobs': -1,
    'random_state': 42,
}

# === CV Settings ===
N_FOLDS        = 5             # Number of time-based folds

# === Output dirs ===
OUT_DIR_ROOT   = str(REPO_ROOT / "output" / "validation/xgboost")
OUT_DIR_CITY   = os.path.join(OUT_DIR_ROOT, "city")
OUT_DIR_SUMMARY= os.path.join(OUT_DIR_ROOT, "summary")
os.makedirs(OUT_DIR_CITY, exist_ok=True)
os.makedirs(OUT_DIR_SUMMARY, exist_ok=True)

# === Utilities ===

def build_city_sequences(df, city_idx, pred_len):
    """
    Returns sequences for a single city using historical data only.
    Same logic as LSTM versions, but we will reshape later.
    """
    df_h = df[(df['year'] >= HIST_START) & (df['year'] <= HIST_END)].sort_values('year')
    if df_h.empty:
        return [], [], [], [], [], []
        
    X = df_h[VARIABLES].values.astype(np.float32)
    y = df_h['co2'].values.astype(np.float32)
    years = df_h['year'].values
    
    X_enc, Y, idx, years_enc_list, years_dec_list = [], [], [], [], []
    
    # Sliding window
    for i in range(len(X) - SEQ_LEN - pred_len + 1):
        enc = X[i:i + SEQ_LEN]
        tgt = y[i + SEQ_LEN: i + SEQ_LEN + pred_len]
        yrs_enc = years[i:i + SEQ_LEN]
        yrs_dec = years[i + SEQ_LEN: i + SEQ_LEN + pred_len]

        X_enc.append(enc)
        Y.append(tgt)
        years_enc_list.append(yrs_enc)
        years_dec_list.append(yrs_dec)
        idx.append(city_idx)
        
    if not X_enc:
        return (np.zeros((0, SEQ_LEN, len(VARIABLES)), np.float32),
                np.zeros((0, SEQ_LEN), np.int32),
                np.zeros((0, pred_len), np.int32),
                np.zeros((0, pred_len), np.float32),
                np.zeros((0,), np.int64))
                
    return (np.array(X_enc), np.array(years_enc_list, dtype=np.int32),
            np.array(years_dec_list, dtype=np.int32),
            np.array(Y), np.array(idx, dtype=np.int64))

def contiguous_time_folds(n_samples, n_folds):
    idx = np.arange(n_samples)
    return np.array_split(idx, n_folds)

def flatten_features(X_3d, city_indices):
    """
    Flattens [N, SEQ_LEN, Feat] -> [N, SEQ_LEN * Feat]
    And appends City_ID as an extra column.
    """
    N, T, F = X_3d.shape
    X_flat = X_3d.reshape(N, -1) # [N, T*F]
    
    # Append City ID as a feature
    # city_indices is [N], reshape to [N, 1]
    X_combined = np.hstack([city_indices.reshape(-1, 1), X_flat])
    return X_combined

# === Core Training (CV Loop) ===
def train_one_country_cv5(df_all, country_code):
    df_single = df_all[df_all['GID_0'] == country_code]
    if df_single.empty:
        return None, {"country": country_code, "reason": "no_rows"}

    cities = df_single['UID'].unique()
    if len(cities) == 0:
        return None, {"country": country_code, "reason": "no_cities"}

    city2idx = {city: i for i, city in enumerate(cities)}
    idx2city = {i: c for c, i in city2idx.items()}

    # Prepare Sequences
    per_city_seq = {}
    for city in cities:
        df_c = df_single[df_single['UID'] == city].sort_values('year')
        if df_c['year'].nunique() < SEQ_LEN + PRED_LEN_TRAIN: continue
        if df_c[['co2'] + VARIABLES].isna().any().any(): continue

        Xenc, _, yrs_dec, Y, idx = build_city_sequences(df_c, city2idx[city], PRED_LEN_TRAIN)
        if len(Xenc) == 0: continue
        
        folds = contiguous_time_folds(len(Xenc), N_FOLDS)
        per_city_seq[city] = {
            "Xenc": Xenc, "Y": Y, "idx": idx, "Ydec": yrs_dec,
            "folds": folds
        }

    if not per_city_seq:
        return None, {"country": country_code, "reason": "insufficient_history"}

    fold_metrics = []
    per_fold_paths = []

    # === CV Loop ===
    for k in range(N_FOLDS):
        per_city_split = {}
        for city, seq in per_city_seq.items():
            folds = seq["folds"]
            if len(folds[k]) == 0: continue
            
            val_idx = folds[k]
            min_val = int(val_idx.min())
            train_idx = np.arange(0, min_val, dtype=int)
            
            if len(train_idx) == 0: continue 
            
            per_city_split[city] = {
                "Xenc_tr": seq["Xenc"][train_idx], "Y_tr": seq["Y"][train_idx],
                "Xenc_va": seq["Xenc"][val_idx],   "Y_va": seq["Y"][val_idx],
                "Ydec_tr": seq["Ydec"][train_idx], "Ydec_va": seq["Ydec"][val_idx]
            }

        if not per_city_split:
            fold_metrics.append({"fold": k+1, "train_r2": None})
            continue

        # Fit Scalers (Train Only)
        city_x_scalers, city_y_scalers = {}, {}
        for city, d in per_city_split.items():
            # Fit X scaler on historical window features
            enc_flat = d["Xenc_tr"].reshape(-1, len(VARIABLES))
            sx = StandardScaler().fit(enc_flat)
            sy = StandardScaler().fit(d["Y_tr"].reshape(-1, 1))
            city_x_scalers[city] = sx
            city_y_scalers[city] = sy

        # Apply Scaling
        def scale_x(X, city):
            sx = city_x_scalers[city]
            f_dim = len(VARIABLES)
            return sx.transform(X.reshape(-1, f_dim)).reshape(X.shape).astype(np.float32)

        Xenc_tr_list, y_tr_list, cb_tr_list, yrs_tr_list = [],[],[],[]
        Xenc_va_list, y_va_list, cb_va_list, yrs_va_list = [],[],[],[]

        for city, d in per_city_split.items():
            Xenc_tr = scale_x(d["Xenc_tr"], city)
            Xenc_va = scale_x(d["Xenc_va"], city)
            
            sy = city_y_scalers[city]
            y_tr = sy.transform(d["Y_tr"].reshape(-1,1)).reshape(d["Y_tr"].shape)
            y_va = sy.transform(d["Y_va"].reshape(-1,1)).reshape(d["Y_va"].shape)

            Xenc_tr_list.append(Xenc_tr); y_tr_list.append(y_tr)
            Xenc_va_list.append(Xenc_va); y_va_list.append(y_va)
            
            cidx = city2idx[city]
            cb_tr_list.append(np.full(len(Xenc_tr), cidx, dtype=np.int32))
            cb_va_list.append(np.full(len(Xenc_va), cidx, dtype=np.int32))
            yrs_tr_list.append(d["Ydec_tr"])
            yrs_va_list.append(d["Ydec_va"])

        # Concatenate
        Xenc_train_3d = np.concatenate(Xenc_tr_list, axis=0)
        y_train       = np.concatenate(y_tr_list, axis=0) # [N, Pred_Len]
        cb_train      = np.concatenate(cb_tr_list, axis=0)
        yrs_train     = np.concatenate(yrs_tr_list, axis=0)

        Xenc_val_3d   = np.concatenate(Xenc_va_list, axis=0)
        y_val         = np.concatenate(y_va_list, axis=0)
        cb_val        = np.concatenate(cb_va_list, axis=0)
        yrs_val       = np.concatenate(yrs_va_list, axis=0)

        # === Flatten for XGBoost ===
        # Reshape [N, Seq, Feat] -> [N, Seq*Feat + 1(CityID)]
        X_train_flat = flatten_features(Xenc_train_3d, cb_train)
        X_val_flat   = flatten_features(Xenc_val_3d, cb_val)

        # === Model Training ===
        # Use MultiOutputRegressor to handle [N, 4] output
        model = MultiOutputRegressor(XGBRegressor(**XGB_PARAMS))
        
        # Fit
        model.fit(X_train_flat, y_train)
        
        # Predict
        pred_train = model.predict(X_train_flat)
        pred_val   = model.predict(X_val_flat)

        # === Metrics ===
        # Inverse transform for metrics (Flatten first)
        def inverse_flatten(pred, true, c_indices):
            p_list, t_list = [], []
            for i in range(len(pred)):
                c = int(c_indices[i])
                scaler = city_y_scalers[idx2city[c]]
                p_inv = scaler.inverse_transform(pred[i].reshape(-1,1)).reshape(-1)
                t_inv = scaler.inverse_transform(true[i].reshape(-1,1)).reshape(-1)
                p_list.extend(p_inv)
                t_list.extend(t_inv)
            return np.array(p_list), np.array(t_list)

        p_tr_inv, t_tr_inv = inverse_flatten(pred_train, y_train, cb_train)
        p_va_inv, t_va_inv = inverse_flatten(pred_val,   y_val,   cb_val)

        tr_r2 = r2_score(t_tr_inv, p_tr_inv)
        tr_rmse = np.sqrt(mean_squared_error(t_tr_inv, p_tr_inv))
        va_r2 = r2_score(t_va_inv, p_va_inv)
        va_rmse = np.sqrt(mean_squared_error(t_va_inv, p_va_inv))

        print(f"[{country_code} F{k+1}] Tr R2: {tr_r2:.4f} | Va R2: {va_r2:.4f} | Va RMSE: {va_rmse:.4f}")

        fold_metrics.append({
            "fold": k+1, "train_r2": tr_r2, "train_rmse": tr_rmse, "val_r2": va_r2, "val_rmse": va_rmse
        })

        # === Export Predictions ===
        def make_recs(pred_norm, true_norm, c_indices, years, split_name):
            recs = []
            for i in range(len(pred_norm)):
                c = int(c_indices[i])
                scaler = city_y_scalers[idx2city[c]]
                p_inv = scaler.inverse_transform(pred_norm[i].reshape(-1,1)).reshape(-1)
                t_inv = scaler.inverse_transform(true_norm[i].reshape(-1,1)).reshape(-1)
                uid = idx2city[c]
                yr_row = years[i]
                for t in range(len(yr_row)):
                    recs.append({
                        "UID": uid, "GID_0": country_code, "year": int(yr_row[t]),
                        "co2_true": float(t_inv[t]), "co2_pred": float(p_inv[t]),
                        "split": split_name
                    })
            return recs

        recs_tr = make_recs(pred_train, y_train, cb_train, yrs_train, f"train_fold{k+1}")
        recs_va = make_recs(pred_val,   y_val,   cb_val,   yrs_val,   f"val_fold{k+1}")
        
        df_fold = pd.DataFrame(recs_tr + recs_va)
        fp_fold = os.path.join(OUT_DIR_CITY, f"{country_code.lower()}_fold{k+1}_pred_xgb.csv")
        df_fold.to_csv(fp_fold, index=False)
        per_fold_paths.append(fp_fold)

    # Summary
    df_met = pd.DataFrame(fold_metrics)
    summary = {
        "country": country_code,
        "n_cities": len(city2idx),
        "avg_val_r2": df_met["val_r2"].mean(),
        "avg_val_rmse": df_met["val_rmse"].mean()
    }
    df_met.to_csv(os.path.join(OUT_DIR_SUMMARY, f"{country_code.lower()}_metrics_xgb.csv"), index=False)
    
    dfs = [pd.read_csv(p) for p in per_fold_paths if os.path.exists(p)]
    df_all_folds = pd.concat(dfs, ignore_index=True) if dfs else None
    
    return df_all_folds, summary

if __name__ == "__main__":
    print("Loading datasets...")
    df = pd.read_csv(CITY_DATA_PATH).copy()
    print(f"  City data: {CITY_DATA_PATH}")
    COUNTRY_CODES = [c for c in COUNTRY_CODES if c in set(df["GID_0"])]

    all_preds, all_summaries = [], []
    
    for cc in COUNTRY_CODES:
        print(f"\n=== Processing {cc} (XGBoost) ===")
        res, summary = train_one_country_cv5(df, cc)
        
        if res is None:
            print(f"  Skipped {cc}: {summary.get('reason')}")
            continue
            
        all_preds.append(res)
        all_summaries.append(summary)
        print(f"  Done {cc}: Val R2={summary['avg_val_r2']:.4f}")

    if all_preds:
        df_total = pd.concat(all_preds, ignore_index=True)
        fp_out = os.path.join(OUT_DIR_CITY, "annexI_all_cv5_xgboost.csv")
        df_total.to_csv(fp_out, index=False)
        print(f"\nSaved global XGBoost results to {fp_out}")
        
    if all_summaries:
        pd.DataFrame(all_summaries).to_csv(os.path.join(OUT_DIR_SUMMARY, "annexI_summary_xgboost.csv"), index=False)

    print("\nCompleted.")