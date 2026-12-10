# -*- coding: utf-8 -*-
"""
Created on Wed Dec  3 23:54:13 2025
"""

import pandas as pd

# ================= Config =================
PRED_CSV = r"output/v18/results/results_m95v19_admin1.csv"

# Output: top-3 increasing/decreasing cities per country
OUT_CSV  = r"output/v18/time_series/scenario_top3_inc_dec_city.csv"

# Filters
SCENARIOS  = ["BAU", "SSP1", "SSP5"]
NEED_YEARS = [2021, 2035, 2036, 2050]

# Required columns
USE_COLS   = ["GID_0", "UID", "city_name", "year", "co2_mu", "scenario", "cluster", "pop", "admin_1"]

# ================= Functions =================
def build_city_panel(df_sub):
    """Build a city panel; geography and cluster are kept in the index."""
    cols_needed = ["UID", "year", "co2_mu", "admin_1", "city_name", "GID_0", "cluster"]
    d_all = df_sub[cols_needed].copy()
    
    if d_all.empty: return pd.DataFrame()

    d_all["year"] = pd.to_numeric(d_all["year"], errors="coerce").astype("Int64")
    
    # Pivot with all attributes in the index
    # Index: UID, GID_0, admin_1, city_name, cluster
    p = d_all[d_all["year"].isin(NEED_YEARS)].pivot_table(
        index=["UID", "GID_0", "admin_1", "city_name", "cluster"], 
        columns="year", 
        values="co2_mu", 
        aggfunc="first"
    )
    
    if p.empty or not all(y in p.columns for y in NEED_YEARS):
        return pd.DataFrame()
    
    # Require data in the first and last year
    ok = p[NEED_YEARS].notna().all(axis=1) & (p[2021] != 0) & (p[2050] != 0)
    p = p.loc[ok]
    
    if p.empty: return pd.DataFrame()

    p = p.rename(columns={2021: "c2021", 2035: "c2035", 2036: "c2036", 2050: "c2050"})

    # Helper columns for classification
    p["x1"] = (p["c2021"] + p["c2035"]) / 2.0
    p["x2"] = (p["c2036"] + p["c2050"]) / 2.0

    return p

def compute_city_details(panel):
    """
    Per-city metrics (type, growth rates).
    """
    if panel.empty: return None

    # 1. Core variables
    c21, c35 = panel["c2021"], panel["c2035"]
    c36, c50 = panel["c2036"], panel["c2050"]

    r1 = (c35 - c21) / c21
    r2 = (c50 - c36) / c36
    
    total_diff = c50 - c21
    total_pct  = (c50 - c21) / c21

    # 2. Assemble rows
    rows = []
    
    # Index: (UID, GID_0, admin_1, city_name, cluster)
    for idx in panel.index:
        uid, gid, adm1, city, clust = idx
        
        row = {
            "UID": uid,
            "GID_0": gid,
            "admin_1": adm1,
            "City": city,
            "Cluster": clust,
            "CO2_2021": c21.loc[idx],
            "CO2_2050": c50.loc[idx],
            "R1 (2021-2035)": r1.loc[idx],
            "R2 (2036-2050)": r2.loc[idx],
            "Total_Diff": total_diff.loc[idx],
            "Total_Pct": total_pct.loc[idx]
        }
        
        rows.append(row)

    return pd.DataFrame(rows)

# ================= Main =================

def main():
    print(f"Reading Data from: {PRED_CSV}")
    cols_in_file = pd.read_csv(PRED_CSV, nrows=1).columns
    use_cols_act = [c for c in USE_COLS if c in cols_in_file]
    
    # Load all countries
    df = pd.read_csv(PRED_CSV, usecols=use_cols_act)
    
    # Filter by scenario
    df = df[df["scenario"].isin(SCENARIOS)]
    
    if df.empty:
        print("Dataframe empty after filtering scenarios.")
        return

    all_results = []
    avail_scenarios = [s for s in SCENARIOS if s in df["scenario"].unique()]

    for scen in avail_scenarios:
        print(f"Processing Scenario: {scen}...")
        df_s = df[df["scenario"] == scen]
        
        # 1. Build panel
        panel = build_city_panel(df_s)
        
        if panel.empty: 
            print(f"  No valid panel data for {scen}")
            continue

        # 2050 minus 2021 total, used for ranking
        panel["Total_Diff_temp"] = panel["c2050"] - panel["c2021"]

        # 2. Top-3 increases/decreases per country
        unique_countries = panel.index.get_level_values("GID_0").unique()
        
        top_cities_indices = []
        
        for country in unique_countries:
            sub_p = panel[panel.index.get_level_values("GID_0") == country]
            
            # Top-3 increases
            sub_inc = sub_p[sub_p["Total_Diff_temp"] > 0]
            top3_inc = sub_inc.sort_values(by="Total_Diff_temp", ascending=False).head(3)
            
            # Top-3 decreases
            sub_dec = sub_p[sub_p["Total_Diff_temp"] < 0]
            top3_dec = sub_dec.sort_values(by="Total_Diff_temp", ascending=True).head(3)
            
            top_cities_indices.extend(top3_inc.index.tolist())
            top_cities_indices.extend(top3_dec.index.tolist())
        
        # Drop helper column
        panel = panel.drop(columns=["Total_Diff_temp"])

        # 3. Keep only selected cities
        if not top_cities_indices:
            continue
            
        panel_top = panel.loc[top_cities_indices]
        
        # 4. Detailed metrics
        city_stats = compute_city_details(panel_top)
        
        if city_stats is not None and not city_stats.empty:
            city_stats["scenario"] = scen
            
            # Column order
            cols_order = [
                "scenario", "GID_0", "admin_1", "City", "Cluster", "UID", 
                "CO2_2021", "CO2_2050", "Total_Diff", "Total_Pct", 
                "R1 (2021-2035)", "R2 (2036-2050)"
            ]
            
            final_cols = [c for c in cols_order if c in city_stats.columns]
            all_results.append(city_stats[final_cols])

    # Export
    if all_results:
        final_df = pd.concat(all_results, ignore_index=True)
        
        # Sort: scenario -> country -> Total_Diff (descending)
        final_df = final_df.sort_values(
            by=["scenario", "GID_0", "Total_Diff"], 
            ascending=[True, True, False]
        )
        
        final_df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
        print(f"\n[Done] Saved {len(final_df)} cities (Top 3 Inc & Dec per country) to:\n{OUT_CSV}")
    else:
        print("No valid city data generated.")

if __name__ == "__main__":
    main()