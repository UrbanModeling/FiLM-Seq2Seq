"""
Transformer encoder baseline + 5-fold expanding-window time-series CV.

The script follows the same data preparation, city-wise scaling, folds, metrics,
and exports as the RF/XGBoost/Simple-LSTM comparison scripts.  It uses only the
12-year historical feature window; future explanatory variables are not exposed
to the model.  A city embedding and learned positional embedding are added before
the Transformer encoder, and the final token predicts the four-year horizon.
"""

import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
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

SEQ_LEN        = 12            # input sequence length
PRED_LEN_TRAIN = 4             # prediction horizon
BATCH_SIZE     = 128
EPOCHS         = 50
LR             = 8e-4
WEIGHT_DECAY   = 1e-5
EMB_DIM        = 12            # City embedding size
HIDDEN_DIM     = 128           # Transformer model dimension
NUM_LAYERS     = 2
N_HEADS        = 4
FF_DIM         = 256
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
OUT_DIR_ROOT   = str(REPO_ROOT / "output" / "validation/transformer")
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
    if df_h.empty:
        return [], [], [], [], [], []
        
    X = df_h[VARIABLES].values.astype(np.float32)
    y = df_h['co2'].values.astype(np.float32)
    years = df_h['year'].values
    
    X_enc, Y, X_dec, idx, years_enc_list, years_dec_list = [], [], [], [], [], []
    
    # Sliding window
    for i in range(len(X) - SEQ_LEN - pred_len + 1):
        enc = X[i:i + SEQ_LEN]
        dec = X[i + SEQ_LEN: i + SEQ_LEN + pred_len] # scaling compatibility only; never used as model input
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
    idx = np.arange(n_samples)
    return np.array_split(idx, n_folds)

# === Model: Transformer Encoder Baseline ===
class TransformerBaseline(nn.Module):
    def __init__(self, n_cities, emb_dim, feat_dim, hidden_dim, pred_len,
                 seq_len, n_heads=4, num_layers=2, ff_dim=256, dropout=0.1):
        super().__init__()
        self.city_emb = nn.Embedding(n_cities, emb_dim)
        self.input_proj = nn.Linear(feat_dim + emb_dim, hidden_dim)
        self.pos_emb = nn.Parameter(torch.zeros(1, seq_len, hidden_dim))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(hidden_dim),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, pred_len)
        )

    def forward(self, x_enc, city_idx):
        """
        x_enc: [Batch, Seq_Len, Feat_Dim]
        city_idx: [Batch]
        """
        emb = self.city_emb(city_idx)
        emb_expanded = emb.unsqueeze(1).repeat(1, x_enc.size(1), 1)
        x_input = torch.cat([x_enc, emb_expanded], dim=-1)
        tokens = self.input_proj(x_input) + self.pos_emb[:, :x_enc.size(1)]
        encoded = self.encoder(tokens)
        return self.head(encoded[:, -1, :])

# === Metrics & Helpers ===
def flatten_stepwise(arr_2d):
    return arr_2d.reshape(-1)

def calculate_metrics(model, loader, device, sy_list=None):
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        # Note: xb_dec is ignored in this model
        for xb_enc, _, _, _, city_idx, yb in loader:
            xb_enc = xb_enc.to(device)
            city_idx = city_idx.to(device)
            yb = yb.to(device)
            
            pred = model(xb_enc, city_idx)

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

def predict_mu(model, Xenc_np, city_idx_np, device, batch_size=512):
    model.eval()
    outs = []
    with torch.no_grad():
        n = len(Xenc_np)
        for i in range(0, n, batch_size):
            xb_enc = torch.from_numpy(Xenc_np[i:i+batch_size].astype(np.float32)).to(device)
            cb     = torch.from_numpy(city_idx_np[i:i+batch_size].astype(np.int64)).to(device)
            pred = model(xb_enc, cb)
            outs.append(pred.cpu().numpy())
    if not outs: return np.zeros((0, 0), dtype=np.float32)
    return np.concatenate(outs, axis=0)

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

        Xenc, Yenc, Xdec, Ydec, Y, idx = build_city_sequences(df_c, city2idx[city], PRED_LEN_TRAIN)
        if len(Xenc) == 0: continue
        
        folds = contiguous_time_folds(len(Xenc), N_FOLDS)
        per_city_seq[city] = {
            "Xenc": Xenc, "Yenc": Yenc,
            "Xdec": Xdec, "Ydec": Ydec,
            "Y": Y, "idx": idx,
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
                "Xdec_tr": seq["Xdec"][train_idx], # used for scaling fit only
                "Xenc_va": seq["Xenc"][val_idx],   "Y_va": seq["Y"][val_idx],
                "Xdec_va": seq["Xdec"][val_idx],   # used for scaling fit only
                "Ydec_tr": seq["Ydec"][train_idx], "Ydec_va": seq["Ydec"][val_idx]
            }

        if not per_city_split:
            fold_metrics.append({"fold": k+1, "train_r2": None})
            continue

        # Fit Scalers (Train Only)
        city_x_scalers, city_y_scalers = {}, {}
        for city, d in per_city_split.items():
            enc_flat = d["Xenc_tr"].reshape(-1, len(VARIABLES))
            dec_flat = d["Xdec_tr"].reshape(-1, len(VARIABLES)) # fit on both history and future feats logic
            sx = StandardScaler().fit(np.vstack([enc_flat, dec_flat]))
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

        # Xdec is not added to loaders because the Transformer uses history only.
        for city, d in per_city_split.items():
            Xenc_tr = scale_x(d["Xenc_tr"], city)
            Xenc_va = scale_x(d["Xenc_va"], city)
            
            sy = city_y_scalers[city]
            y_tr = sy.transform(d["Y_tr"].reshape(-1,1)).reshape(d["Y_tr"].shape)
            y_va = sy.transform(d["Y_va"].reshape(-1,1)).reshape(d["Y_va"].shape)

            Xenc_tr_list.append(Xenc_tr); y_tr_list.append(y_tr)
            Xenc_va_list.append(Xenc_va); y_va_list.append(y_va)
            
            cidx = city2idx[city]
            cb_tr_list.append(np.full(len(Xenc_tr), cidx, dtype=np.int64))
            cb_va_list.append(np.full(len(Xenc_va), cidx, dtype=np.int64))
            yrs_tr_list.append(d["Ydec_tr"])
            yrs_va_list.append(d["Ydec_va"])

        Xenc_train = np.concatenate(Xenc_tr_list, axis=0)
        y_train    = np.concatenate(y_tr_list, axis=0)
        cb_train   = np.concatenate(cb_tr_list, axis=0)
        yrs_train  = np.concatenate(yrs_tr_list, axis=0)

        Xenc_val   = np.concatenate(Xenc_va_list, axis=0)
        y_val      = np.concatenate(y_va_list, axis=0)
        cb_val     = np.concatenate(cb_va_list, axis=0)
        yrs_val    = np.concatenate(yrs_va_list, axis=0)

        # DataLoaders (Xdec removed)
        # We pass dummy tensors for compatibility or just don't pass them.
        # Here we only pass what we need.
        train_ds = TensorDataset(
            torch.from_numpy(Xenc_train), torch.from_numpy(yrs_train),
            torch.from_numpy(np.zeros((len(Xenc_train),1))), # dummy Xdec place holder if needed, or just ignore
            torch.from_numpy(yrs_train),
            torch.from_numpy(cb_train),   torch.from_numpy(y_train)
        )
        val_ds = TensorDataset(
            torch.from_numpy(Xenc_val), torch.from_numpy(yrs_val),
            torch.from_numpy(np.zeros((len(Xenc_val),1))), 
            torch.from_numpy(yrs_val),
            torch.from_numpy(cb_val),   torch.from_numpy(y_val)
        )
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
        val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE)
        
        sy_list = [city_y_scalers.get(idx2city[i]) for i in range(len(city2idx))]

        # Model Init
        model = TransformerBaseline(
            n_cities=len(city2idx),
            emb_dim=EMB_DIM,
            feat_dim=len(VARIABLES),
            hidden_dim=HIDDEN_DIM,
            pred_len=PRED_LEN_TRAIN,
            seq_len=SEQ_LEN,
            n_heads=N_HEADS,
            num_layers=NUM_LAYERS,
            ff_dim=FF_DIM,
            dropout=DROPOUT
        ).to(DEVICE)
        
        optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=5)
        criterion = nn.MSELoss()

        # Training
        best_val = float('inf'); best_state = None
        train_hist, val_hist = [], []

        for epoch in range(1, EPOCHS+1):
            model.train()
            loss_sum, n_sum = 0.0, 0
            # Note: We ignore the 3rd and 4th element (Xdec, Ydec)
            for xb_enc, _, _, _, cb, yb in train_loader:
                xb_enc, cb, yb = xb_enc.to(DEVICE), cb.to(DEVICE), yb.to(DEVICE)
                pred = model(xb_enc, cb)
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
                for xb_enc, _, _, _, cb, yb in val_loader:
                    xb_enc, cb, yb = xb_enc.to(DEVICE), cb.to(DEVICE), yb.to(DEVICE)
                    pred = model(xb_enc, cb)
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
            os.path.join(OUT_DIR_LOSS, f"{country_code.lower()}_fold{k+1}_train_loss_transformer.csv"), index=False)
        pd.DataFrame({"epoch": range(1,len(val_hist)+1), "mse": val_hist}).to_csv(
            os.path.join(OUT_DIR_LOSS, f"{country_code.lower()}_fold{k+1}_val_loss_transformer.csv"), index=False)

        # Metrics & Preds
        tr_r2, tr_rmse = calculate_metrics(model, train_loader, DEVICE, sy_list)
        va_r2, va_rmse = calculate_metrics(model, val_loader, DEVICE, sy_list)
        
        fold_metrics.append({
            "fold": k+1, "train_r2": tr_r2, "train_rmse": tr_rmse, "val_r2": va_r2, "val_rmse": va_rmse
        })

        # Predictions (Deterministic)
        mu_tr = predict_mu(model, Xenc_train, cb_train, DEVICE)
        mu_va = predict_mu(model, Xenc_val,   cb_val,   DEVICE)

        def make_recs(mu_norm, y_norm, cidx, years, split_name):
            recs = []
            for i in range(mu_norm.shape[0]):
                c = int(cidx[i]); scaler = sy_list[c]
                yr = years[i]
                val_pred = scaler.inverse_transform(mu_norm[i].reshape(-1,1)).reshape(-1)
                val_true = scaler.inverse_transform(y_norm[i].reshape(-1,1)).reshape(-1)
                uid = idx2city[c]
                for t, year in enumerate(yr):
                    recs.append({
                        "UID": uid, "GID_0": country_code, "year": int(year),
                        "co2_true": float(val_true[t]), "co2_pred": float(val_pred[t]),
                        "split": split_name
                    })
            return recs

        recs_tr = make_recs(mu_tr, y_train, cb_train, yrs_train, f"train_fold{k+1}")
        recs_va = make_recs(mu_va, y_val,   cb_val,   yrs_val,   f"val_fold{k+1}")
        
        df_fold = pd.DataFrame(recs_tr + recs_va)
        fp_fold = os.path.join(OUT_DIR_CITY, f"{country_code.lower()}_fold{k+1}_pred_transformer.csv")
        df_fold.to_csv(fp_fold, index=False)
        per_fold_paths.append(fp_fold)

        torch.save({
            "state_dict": model.state_dict(),
            "config": {
                "fold": k+1, "vars": VARIABLES, "seq_len": SEQ_LEN,
                "pred_len": PRED_LEN_TRAIN, "emb_dim": EMB_DIM,
                "hidden_dim": HIDDEN_DIM, "n_heads": N_HEADS,
                "num_layers": NUM_LAYERS, "ff_dim": FF_DIM,
                "dropout": DROPOUT,
                "scalers": {k:v for k,v in city_x_scalers.items()}
            }
        }, os.path.join(OUT_DIR_MODELS, f"{country_code}_transformer_fold{k+1}.pt"))

    # Summary
    df_met = pd.DataFrame(fold_metrics)
    summary = {
        "country": country_code,
        "n_cities": len(city2idx),
        "avg_val_r2": df_met["val_r2"].mean(),
        "avg_val_rmse": df_met["val_rmse"].mean()
    }
    df_met.to_csv(os.path.join(OUT_DIR_SUMMARY, f"{country_code.lower()}_metrics_transformer.csv"), index=False)
    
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
        print(f"\n=== Processing {cc} (Transformer) ===")
        res, summary = train_one_country_cv5(df, cc)
        
        if res is None:
            print(f"  Skipped {cc}: {summary.get('reason')}")
            continue
            
        all_preds.append(res)
        all_summaries.append(summary)
        print(f"  Done {cc}: Val R2={summary['avg_val_r2']:.4f}")

    if all_preds:
        df_total = pd.concat(all_preds, ignore_index=True)
        fp_out = os.path.join(OUT_DIR_CITY, "annexI_all_cv5_transformer.csv")
        df_total.to_csv(fp_out, index=False)
        print(f"\nSaved global Transformer results to {fp_out}")
        
    if all_summaries:
        pd.DataFrame(all_summaries).to_csv(os.path.join(OUT_DIR_SUMMARY, "annexI_summary_transformer.csv"), index=False)

    print("\nCompleted.")
