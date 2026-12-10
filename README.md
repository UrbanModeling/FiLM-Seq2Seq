# City-level CO₂ Projection: FiLMSeq2Seq with Urban Typology

Code for the paper **[Heterogeneous urban decarbonization pathways revealed by typological and machine learning frameworks: A global analysis across Annex I cities](https://doi.org/10.1016/j.uclim.2026.103160)**, *Urban Climate*, 70, 103160 (2026).

## Quick start

```bash
pip install -r requirements.txt
python pipeline/03_projection/filmseq2seq_ssp_projection.py   # BAU / SSP1 / SSP5 projections to 2050
python pipeline/04_validation/filmseq2seq_time_cv.py          # 5-fold time-based cross-validation
```

This runs on the bundled sample. Results are saved to `output/projection/` and `output/validation/`. Run scripts from the repository root.

## Data

- **Sample** (`data/sample/`): 150 random cities (50 each from USA, JPN, DEU), 2001–2020.
  - `city_sample.csv`: 5 features (`gdp`, `pop`, `builtup_area`, `cropland_area`, `forest_area`), target `co2` (t CO₂), `ssp_co2`, typology `cluster`.
  - `ssp_sample.csv`: SSP1–SSP5 trajectories of the 5 features, 2005–2100.
- **Full dataset**: place it at `data/raw/city_data.csv` and `data/raw/ssp_data.csv`; it is used automatically instead of the sample.

## Sample results

Validation R² (5-fold time-based CV, default settings):

| Model | DEU | JPN | USA |
|---|---|---|---|
| FiLMSeq2Seq | 0.965 | 0.997 | 0.990 |
| LSTM | 0.964 | 0.997 | 0.990 |
| Transformer | 0.965 | 0.997 | 0.989 |
| Random forest | 0.968 | 0.997 | 0.990 |
| XGBoost | 0.967 | 0.996 | 0.985 |

Change in mean city CO₂, 2021–2050:

| Scenario | DEU | JPN | USA |
|---|---|---|---|
| BAU | 0.0% | −10.7% | −28.8% |
| SSP1 | +0.1% | −6.2% | −24.9% |
| SSP5 | 0.0% | −7.0% | −33.8% |

Results on the small sample differ from the paper; use the full dataset to reproduce it.

## Model comparison

Baselines in Supplementary Fig. 6 (same data, folds and seed):

```bash
python pipeline/04_validation/baseline_lstm_time_cv.py
python pipeline/04_validation/baseline_transformer_time_cv.py
python pipeline/04_validation/baseline_random_forest_time_cv.py
python pipeline/04_validation/baseline_xgboost_time_cv.py
```

## Configuration

Edit the configuration block at the top of each script (countries, scenarios, features, epochs, folds, MC samples, etc.). A GPU is used when available.

## Model

- LSTM encoder–decoder with Luong attention, one model per country
- City embedding modulates input features via FiLM
- Future features: linear trend (BAU) or 50/50 blend of SSP trajectory and linear trend (SSP1, SSP5)
- Uncertainty: Monte Carlo Dropout, 20 samples, 5–95% interval

## Repository Structure

```
├── data/sample/                  # Bundled sample data (150 cities, 2001–2020)
├── data/raw/                     # Place the full dataset here (optional)
├── pipeline/
│   ├── 01_preprocessing/         # Data preparation and emission downscaling
│   ├── 02_typology/              # Urban typology clustering (K-means, k = 5)
│   ├── 03_projection/            # FiLMSeq2Seq SSP/BAU projections
│   └── 04_validation/            # Time-based CV of FiLMSeq2Seq and comparison models
├── analysis/                     # Statistical and ablation analyses
└── visualization/                # Main-text and supplementary figures (fig02–fig05, supp_fig01–06)
```

Only `03_projection` and `04_validation` run on the sample. The other steps need the original source data; set the paths at the top of each script. Order:

1. `01_preprocessing`: `convert_ssp_units` → `downscale_ssp_co2` → `convert_historical_units` → `clean_merged_city_data` → `downscale_unfccc_co2` (→ `replace_gdp_population`)
2. `02_typology`: `select_cluster_count` → `fit_city_typologies` → `merge_typology_labels`
3. `03_projection`, `04_validation`, then `analysis/` and `visualization/`

## Citation

If you use this code, please cite:

```bibtex
@article{Jin_2026,
  title     = {Heterogeneous urban decarbonization pathways revealed by typological and machine learning frameworks: A global analysis across Annex I cities},
  author    = {Jin, Yukai and Sharifi, Ayyoob},
  journal   = {Urban Climate},
  volume    = {70},
  pages     = {103160},
  year      = {2026},
  publisher = {Elsevier},
  doi       = {10.1016/j.uclim.2026.103160}
}
```

## License

MIT License. See `LICENSE`.
