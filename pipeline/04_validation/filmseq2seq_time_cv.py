"""
FiLM Seq2Seq (v19 modified) + 5-Fold Time-based CV (No Monte Carlo)
- Based on v19: Retains FiLM architecture.
- Based on v17: Implements 5-fold expanding window Cross-Validation on history.
- NO future extrapolation/scenarios.
- NO Monte Carlo uncertainty (deterministic only).
- Validates model stability on historical data.

Created: 2025-12-09 (JST)
"""

import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler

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

# Variables to use (Target 'co2' is handled separately)
VARIABLES      = ['gdp', 'pop', 'builtup_area', 'cropland_area', 'forest_area', 'ssp_co2']

SEQ_LEN        = 12            # encoder sequence length
PRED_LEN_TRAIN = 4             # decoder steps (prediction window)
BATCH_SIZE     = 128
EPOCHS         = 50
LR             = 8e-4
WEIGHT_DECAY   = 1e-5
EMB_DIM        = 12
ENC_HIDDEN     = 128
DEC_HIDDEN     = 128
NUM_LAYERS     = 2
DROPOUT        = 0.1
CLIP_NORM      = 1.0

# === CV Settings ===
N_FOLDS        = 5             # Number of time-based folds

DEVICE         = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
RANDOM_SEED    = 0
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)

# === Output dirs ===
OUT_DIR_ROOT   = str(REPO_ROOT / "output" / "validation/filmseq2seq")
OUT_DIR_CITY   = os.path.join(OUT_DIR_ROOT, "city")
OUT_DIR_MODELS = os.path.join(OUT_DIR_ROOT, "models")
OUT_DIR_SUMMARY= os.path.join(OUT_DIR_ROOT, "summary")
OUT_DIR_LOSS   = os.path.join(OUT_DIR_ROOT, "loss")
os.makedirs(OUT_DIR_CITY, exist_ok=True)
os.makedirs(OUT_DIR_MODELS, exist_ok=True)
os.makedirs(OUT_DIR_SUMMARY, exist_ok=True)
os.makedirs(OUT_DIR_LOSS, exist_ok=True)

# === Utilities ===

def build_city_sequences(df, city_idx, pred_len):
    """
    Returns sequences for a single city using historical data only.
    """
    df_h = df[(df['year'] >= HIST_START) & (df['year'] <= HIST_END)].sort_values('year')
    # Basic data check
    if df_h.empty:
        return [], [], [], [], [], []
        
    X = df_h[VARIABLES].values.astype(np.float32)
    y = df_h['co2'].values.astype(np.float32)
    years = df_h['year'].values
    
    X_enc, Y, X_dec, idx, years_enc_list, years_dec_list = [], [], [], [], [], []
    
    # Sliding window creation
    for i in range(len(X) - SEQ_LEN - pred_len + 1):
        enc = X[i:i + SEQ_LEN]
        dec = X[i + SEQ_LEN: i + SEQ_LEN + pred_len]
        tgt = y[i + SEQ_LEN: i + SEQ_LEN + pred_len]
        yrs_enc = years[i:i + SEQ_LEN]
        yrs_dec = years[i + SEQ_LEN: i + SEQ_LEN + pred_len]

        X_enc.append(enc)
        X_dec.append(dec)
        Y.append(tgt)
        years_enc_list.append(yrs_enc)
        years_dec_list.append(yrs_dec)
        idx.append(city_idx)
        
    if not X_enc:
        return (np.zeros((0, SEQ_LEN, len(VARIABLES)), np.float32),
                np.zeros((0, SEQ_LEN), np.int32),
                np.zeros((0, pred_len, len(VARIABLES)), np.float32),
                np.zeros((0, pred_len), np.int32),
                np.zeros((0, pred_len), np.float32),
                np.zeros((0,), np.int64))
                
    return (np.array(X_enc), np.array(years_enc_list, dtype=np.int32),
            np.array(X_dec), np.array(years_dec_list, dtype=np.int32),
            np.array(Y), np.array(idx, dtype=np.int64))

def contiguous_time_folds(n_samples, n_folds):
    """
    Splits indices into n_folds contiguous blocks.
    Used for expanding window CV.
    """
    idx = np.arange(n_samples)
    return np.array_split(idx, n_folds)

# === Model (Same as v19) ===
class FiLMSeq2Seq(nn.Module):
    def __init__(self, n_cities, emb_dim, feat_dim,
                 enc_hidden=64, dec_hidden=64, num_layers=2, dropout=0.2):
        super().__init__()
        self.feat_dim  = feat_dim
        self.enc_hidden= enc_hidden
        self.dec_hidden= dec_hidden
        self.num_layers= num_layers

        self.city_emb = nn.Embedding(n_cities, emb_dim)
        self.film_gen = nn.Linear(emb_dim, 2 * feat_dim)  # gamma, beta

        self.encoder = nn.LSTM(feat_dim, enc_hidden, num_layers, batch_first=True, dropout=dropout)
        self.decoder = nn.LSTM(feat_dim, dec_hidden, num_layers, batch_first=True, dropout=dropout)

        # Attention
        self.use_attention = True
        self.enc_out_proj = nn.Linear(enc_hidden, dec_hidden) if enc_hidden != dec_hidden else nn.Identity()
        self.attn_in_proj = nn.Linear(dec_hidden, dec_hidden, bias=False)
        self.head_attn = nn.Sequential(
            nn.Linear(dec_hidden * 2, dec_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dec_hidden, 1)
        )
        # Fallback head
        self.head = nn.Sequential(
            nn.Linear(dec_hidden, dec_hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dec_hidden // 2, 1)
        )

        if enc_hidden != dec_hidden:
            self.bridge_h = nn.Linear(enc_hidden, dec_hidden)
            self.bridge_c = nn.Linear(enc_hidden, dec_hidden)
        else:
            self.bridge_h = self.bridge_c = None

    def apply_film(self, x, city_idx):
        emb = self.city_emb(city_idx)
        gamma, beta = self.film_gen(emb).chunk(2, dim=1)
        return gamma.unsqueeze(1) * x + beta.unsqueeze(1)

    def encode(self, x_enc, city_idx):
        x_mod = self.apply_film(x_enc, city_idx)
        enc_out, (h, c) = self.encoder(x_mod)
        if self.bridge_h is not None:
            h = self.bridge_h(h.transpose(0,1)).transpose(0,1)
            c = self.bridge_c(c.transpose(0,1)).transpose(0,1)
        enc_ctx = self.enc_out_proj(enc_out)
        return (h.contiguous(), c.contiguous()), enc_ctx

    def decode(self, x_dec, hc, city_idx, enc_ctx):
        x_mod = self.apply_film(x_dec, city_idx)
        dec_out, _ = self.decoder(x_mod, hc)

        if self.use_attention:
            q = self.attn_in_proj(dec_out)
            attn_scores = torch.bmm(q, enc_ctx.transpose(1, 2))
            attn_weights = torch.softmax(attn_scores, dim=-1)
            context = torch.bmm(attn_weights, enc_ctx)
            fused = torch.cat([dec_out, context], dim=-1)
            y = self.head_attn(fused).squeeze(-1)
        else:
            y = self.head(dec_out).squeeze(-1)
        return y

    def forward(self, x_enc, city_idx, x_dec):
        hc0, enc_ctx = self.encode(x_enc, city_idx)
        y = self.decode(x_dec, hc0, city_idx, enc_ctx)
        return y

# === Metrics & Helpers ===
def flatten_stepwise(arr_2d):
    return arr_2d.reshape(-1)

def calculate_metrics_seq2seq(model, loader, device, sy_list=None):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for xb_enc, years_enc, xb_dec, years_dec, city_idx, yb in loader:
            xb_enc = xb_enc.to(device); xb_dec = xb_dec.to(device)
            city_idx = city_idx.to(device); yb = yb.to(device)
            pred = model(xb_enc, city_idx, xb_dec)

            if sy_list is None:
                y_true.extend(flatten_stepwise(yb.cpu().numpy()))
                y_pred.extend(flatten_stepwise(pred.cpu().numpy()))
            else:
                pred_np = pred.cpu().numpy()
                yb_np   = yb.cpu().numpy()
                city_np = city_idx.cpu().numpy()
                B, T = pred_np.shape
                for b in range(B):
                    c = int(city_np[b])
                    scaler = sy_list[c]
                    if scaler is None: continue
                    y_pred.extend(scaler.inverse_transform(pred_np[b].reshape(-1,1)).reshape(-1))
                    y_true.extend(scaler.inverse_transform(yb_np[b].reshape(-1,1)).reshape(-1))

    if len(y_true) == 0: return np.nan, np.nan
    y_true = np.array(y_true); y_pred = np.array(y_pred)
    return r2_score(y_true, y_pred), np.sqrt(mean_squared_error(y_true, y_pred))

def predict_mu_seq2seq(model, Xenc_np, Xdec_np, city_idx_np, device, batch_size=512):
    model.eval()
    outs = []
    with torch.no_grad():
        n = len(Xenc_np)
        for i in range(0, n, batch_size):
            xb_enc = torch.from_numpy(Xenc_np[i:i+batch_size].astype(np.float32)).to(device)
            xb_dec = torch.from_numpy(Xdec_np[i:i+batch_size].astype(np.float32)).to(device)
            cb     = torch.from_numpy(city_idx_np[i:i+batch_size].astype(np.int64)).to(device)
            pred = model(xb_enc, cb, xb_dec)
            outs.append(pred.cpu().numpy())
    if not outs: return np.zeros((0, 0), dtype=np.float32)
    return np.concatenate(outs, axis=0)

# === Core Training (CV Loop) ===
def train_one_country_cv5(df_all, country_code):
    df_single = df_all[df_all['GID_0'] == country_code]
    if df_single.empty:
        return None, {"country": country_code, "reason": "no_rows"}, None

    cities = df_single['UID'].unique()
    if len(cities) == 0:
        return None, {"country": country_code, "reason": "no_cities"}, None

    city2idx = {city: i for i, city in enumerate(cities)}
    idx2city = {i: c for c, i in city2idx.items()}

    # Prepare Sequences per city
    per_city_seq = {}
    for city in cities:
        df_c = df_single[df_single['UID'] == city].sort_values('year')
        if df_c['year'].nunique() < SEQ_LEN + PRED_LEN_TRAIN: continue
        if df_c[['co2'] + VARIABLES].isna().any().any(): continue

        Xenc, Yenc, Xdec, Ydec, Y, idx = build_city_sequences(df_c, city2idx[city], PRED_LEN_TRAIN)
        if len(Xenc) == 0: continue
        
        # Split indices into folds
        folds = contiguous_time_folds(len(Xenc), N_FOLDS)
        per_city_seq[city] = {
            "Xenc": Xenc, "Yenc": Yenc,
            "Xdec": Xdec, "Ydec": Ydec,
            "Y": Y, "idx": idx,
            "folds": folds
        }

    if not per_city_seq:
        return None, {"country": country_code, "reason": "insufficient_history"}, None

    fold_metrics = []
    per_fold_paths = []

    # === CV Loop ===
    for k in range(N_FOLDS):
        # 1. Prepare Train/Val Split for Fold k
        per_city_split = {}
        for city, seq in per_city_seq.items():
            folds = seq["folds"]
            if len(folds[k]) == 0: continue
            
            val_idx = folds[k]
            min_val = int(val_idx.min())
            train_idx = np.arange(0, min_val, dtype=int)
            
            if len(train_idx) == 0: continue # Skip if no training data
            
            per_city_split[city] = {
                "Xenc_tr": seq["Xenc"][train_idx], "Yenc_tr": seq["Yenc"][train_idx],
                "Xdec_tr": seq["Xdec"][train_idx], "Ydec_tr": seq["Ydec"][train_idx],
                "Y_tr":    seq["Y"][train_idx],
                
                "Xenc_va": seq["Xenc"][val_idx],   "Yenc_va": seq["Yenc"][val_idx],
                "Xdec_va": seq["Xdec"][val_idx],   "Ydec_va": seq["Ydec"][val_idx],
                "Y_va":    seq["Y"][val_idx]
            }

        if not per_city_split:
            # Fold skipped (likely k=0)
            fold_metrics.append({"fold": k+1, "train_r2": None})
            continue

        # 2. Fit Scalers on TRAIN ONLY
        city_x_scalers, city_y_scalers = {}, {}
        for city, d in per_city_split.items():
            enc_flat = d["Xenc_tr"].reshape(-1, len(VARIABLES))
            dec_flat = d["Xdec_tr"].reshape(-1, len(VARIABLES))
            sx = StandardScaler().fit(np.vstack([enc_flat, dec_flat]))
            sy = StandardScaler().fit(d["Y_tr"].reshape(-1, 1))
            city_x_scalers[city] = sx
            city_y_scalers[city] = sy

        # 3. Apply Scaling & Concat
        def scale_pair(Xenc, Xdec, city):
            sx = city_x_scalers[city]
            f_dim = len(VARIABLES)
            enc_c = sx.transform(Xenc.reshape(-1, f_dim)).reshape(Xenc.shape)
            dec_c = sx.transform(Xdec.reshape(-1, f_dim)).reshape(Xdec.shape)
            return enc_c.astype(np.float32), dec_c.astype(np.float32)

        Xenc_tr_list, Xdec_tr_list, y_tr_list, cb_tr_list, yrs_tr_list = [],[],[],[],[]
        Xenc_va_list, Xdec_va_list, y_va_list, cb_va_list, yrs_va_list = [],[],[],[],[]

        for city, d in per_city_split.items():
            Xenc_tr, Xdec_tr = scale_pair(d["Xenc_tr"], d["Xdec_tr"], city)
            Xenc_va, Xdec_va = scale_pair(d["Xenc_va"], d["Xdec_va"], city)
            sy = city_y_scalers[city]
            y_tr = sy.transform(d["Y_tr"].reshape(-1,1)).reshape(d["Y_tr"].shape)
            y_va = sy.transform(d["Y_va"].reshape(-1,1)).reshape(d["Y_va"].shape)

            Xenc_tr_list.append(Xenc_tr); Xdec_tr_list.append(Xdec_tr); y_tr_list.append(y_tr)
            Xenc_va_list.append(Xenc_va); Xdec_va_list.append(Xdec_va); y_va_list.append(y_va)
            
            cidx = city2idx[city]
            cb_tr_list.append(np.full(len(Xenc_tr), cidx, dtype=np.int64))
            cb_va_list.append(np.full(len(Xenc_va), cidx, dtype=np.int64))
            yrs_tr_list.append(d["Ydec_tr"])
            yrs_va_list.append(d["Ydec_va"])

        Xenc_train = np.concatenate(Xenc_tr_list, axis=0)
        Xdec_train = np.concatenate(Xdec_tr_list, axis=0)
        y_train    = np.concatenate(y_tr_list, axis=0)
        cb_train   = np.concatenate(cb_tr_list, axis=0)
        yrs_train  = np.concatenate(yrs_tr_list, axis=0)

        Xenc_val   = np.concatenate(Xenc_va_list, axis=0)
        Xdec_val   = np.concatenate(Xdec_va_list, axis=0)
        y_val      = np.concatenate(y_va_list, axis=0)
        cb_val     = np.concatenate(cb_va_list, axis=0)
        yrs_val    = np.concatenate(yrs_va_list, axis=0)

        # 4. DataLoaders
        train_ds = TensorDataset(
            torch.from_numpy(Xenc_train), torch.from_numpy(yrs_train),
            torch.from_numpy(Xdec_train), torch.from_numpy(yrs_train),
            torch.from_numpy(cb_train),   torch.from_numpy(y_train)
        )
        val_ds = TensorDataset(
            torch.from_numpy(Xenc_val), torch.from_numpy(yrs_val),
            torch.from_numpy(Xdec_val), torch.from_numpy(yrs_val),
            torch.from_numpy(cb_val),   torch.from_numpy(y_val)
        )
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
        val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE)
        
        sy_list = [city_y_scalers.get(idx2city[i]) for i in range(len(city2idx))]

        # 5. Model Init
        model = FiLMSeq2Seq(len(city2idx), EMB_DIM, len(VARIABLES), ENC_HIDDEN, DEC_HIDDEN, NUM_LAYERS, DROPOUT).to(DEVICE)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=5)
        criterion = nn.MSELoss()

        # 6. Training
        best_val = float('inf'); best_state = None
        train_hist, val_hist = [], []

        for epoch in range(1, EPOCHS+1):
            model.train()
            loss_sum, n_sum = 0.0, 0
            for xb_enc, _, xb_dec, _, cb, yb in train_loader:
                xb_enc, xb_dec, cb, yb = xb_enc.to(DEVICE), xb_dec.to(DEVICE), cb.to(DEVICE), yb.to(DEVICE)
                pred = model(xb_enc, cb, xb_dec)
                loss = criterion(pred, yb)
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
                optimizer.step()
                loss_sum += loss.item() * xb_enc.size(0)
                n_sum += xb_enc.size(0)
            tr_loss = loss_sum / max(1, n_sum)

            model.eval()
            val_sum, vn_sum = 0.0, 0
            with torch.no_grad():
                for xb_enc, _, xb_dec, _, cb, yb in val_loader:
                    xb_enc, xb_dec, cb, yb = xb_enc.to(DEVICE), xb_dec.to(DEVICE), cb.to(DEVICE), yb.to(DEVICE)
                    pred = model(xb_enc, cb, xb_dec)
                    val_sum += criterion(pred, yb).item() * xb_enc.size(0)
                    vn_sum += xb_enc.size(0)
            va_loss = val_sum / max(1, vn_sum)
            
            train_hist.append(tr_loss); val_hist.append(va_loss)
            scheduler.step(va_loss)
            
            if va_loss < best_val:
                best_val = va_loss; best_state = {k: v.cpu() for k,v in model.state_dict().items()}
                
            if epoch % 10 == 0 or epoch == EPOCHS:
                print(f"[{country_code} F{k+1}] Ep{epoch:03d} tr{tr_loss:.4f} va{va_loss:.4f}")

        if best_state: model.load_state_dict(best_state)
        
        # Save Losses
        pd.DataFrame({"epoch": range(1,len(train_hist)+1), "mse": train_hist}).to_csv(
            os.path.join(OUT_DIR_LOSS, f"{country_code.lower()}_fold{k+1}_train_loss_v19cv.csv"), index=False)
        pd.DataFrame({"epoch": range(1,len(val_hist)+1), "mse": val_hist}).to_csv(
            os.path.join(OUT_DIR_LOSS, f"{country_code.lower()}_fold{k+1}_val_loss_v19cv.csv"), index=False)

        # 7. Metrics & Predictions
        tr_r2, tr_rmse = calculate_metrics_seq2seq(model, train_loader, DEVICE, sy_list)
        va_r2, va_rmse = calculate_metrics_seq2seq(model, val_loader, DEVICE, sy_list)
        
        fold_metrics.append({
            "fold": k+1, "train_r2": tr_r2, "train_rmse": tr_rmse, "val_r2": va_r2, "val_rmse": va_rmse
        })

        # Deterministic Predictions
        mu_tr = predict_mu_seq2seq(model, Xenc_train, Xdec_train, cb_train, DEVICE)
        mu_va = predict_mu_seq2seq(model, Xenc_val,   Xdec_val,   cb_val,   DEVICE)

        # 8. Export Data Construction
        def make_recs(mu_norm, y_norm, cidx, years, split_name):
            recs = []
            for i in range(mu_norm.shape[0]):
                c = int(cidx[i]); scaler = sy_list[c]
                yr = years[i]
                
                # Deterministic denorm
                val_pred = scaler.inverse_transform(mu_norm[i].reshape(-1,1)).reshape(-1)
                val_true = scaler.inverse_transform(y_norm[i].reshape(-1,1)).reshape(-1)
                uid = idx2city[c]

                for t, year in enumerate(yr):
                    recs.append({
                        "UID": uid, "GID_0": country_code, "year": int(year),
                        "co2_true": float(val_true[t]),
                        "co2_pred": float(val_pred[t]),
                        "split": split_name
                    })
            return recs

        recs_tr = make_recs(mu_tr, y_train, cb_train, yrs_train, f"train_fold{k+1}")
        recs_va = make_recs(mu_va, y_val,   cb_val,   yrs_val,   f"val_fold{k+1}")
        
        df_fold = pd.DataFrame(recs_tr + recs_va)
        fp_fold = os.path.join(OUT_DIR_CITY, f"{country_code.lower()}_fold{k+1}_pred_v19cv.csv")
        df_fold.to_csv(fp_fold, index=False)
        per_fold_paths.append(fp_fold)

        # Save Checkpoint
        torch.save({
            "state_dict": model.state_dict(),
            "config": {"fold": k+1, "vars": VARIABLES, "scalers": {k:v for k,v in city_x_scalers.items()}}
        }, os.path.join(OUT_DIR_MODELS, f"{country_code}_v19cv_fold{k+1}.pt"))

    # Summary
    df_met = pd.DataFrame(fold_metrics)
    summary = {
        "country": country_code,
        "n_cities": len(city2idx),
        "avg_val_r2": df_met["val_r2"].mean(),
        "avg_val_rmse": df_met["val_rmse"].mean()
    }
    df_met.to_csv(os.path.join(OUT_DIR_SUMMARY, f"{country_code.lower()}_metrics_v19cv.csv"), index=False)
    
    # Merge fold preds
    dfs = [pd.read_csv(p) for p in per_fold_paths if os.path.exists(p)]
    df_all_folds = pd.concat(dfs, ignore_index=True) if dfs else None
    
    return df_all_folds, summary, per_fold_paths


if __name__ == "__main__":
    print("Loading datasets...")
    df = pd.read_csv(CITY_DATA_PATH).copy()
    print(f"  City data: {CITY_DATA_PATH}")
    COUNTRY_CODES = [c for c in COUNTRY_CODES if c in set(df["GID_0"])]

    all_preds, all_summaries = [], []
    
    for cc in COUNTRY_CODES:
        print(f"\n=== Processing {cc} (5-Fold CV No-MC) ===")
        res, summary, _ = train_one_country_cv5(df, cc)
        
        if res is None:
            print(f"  Skipped {cc}: {summary.get('reason')}")
            continue
            
        all_preds.append(res)
        all_summaries.append(summary)
        print(f"  Done {cc}: Val R2={summary['avg_val_r2']:.4f}")

    if all_preds:
        df_total = pd.concat(all_preds, ignore_index=True)
        fp_out = os.path.join(OUT_DIR_CITY, "annexI_all_cv5_v19_nomc.csv")
        df_total.to_csv(fp_out, index=False)
        print(f"\nSaved global CV results to {fp_out}")
        
    if all_summaries:
        pd.DataFrame(all_summaries).to_csv(os.path.join(OUT_DIR_SUMMARY, "annexI_summary_v19cv_nomc.csv"), index=False)

    print("\nCompleted.")