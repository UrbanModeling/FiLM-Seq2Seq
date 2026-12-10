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

- **Sample** (`data/sample/`): `city_sample.csv` has 150 randomly selected cities (50 each from the USA, Japan and Germany), 2001–2020, with the five projection features (`gdp`, `pop`, `builtup_area`, `cropland_area`, `forest_area`), the target `co2` (downscaled UNFCCC emissions, t CO₂), `ssp_co2` (used in validation) and the urban typology label `cluster`. `ssp_sample.csv` has the SSP1–SSP5 trajectories of the five features, 2005–2100.
- **Full dataset**: place it at `data/raw/city_data.csv` and `data/raw/ssp_data.csv`; it is used automatically instead of the sample, and all 42 countries in `COUNTRY_CODES` are processed.

See `docs/data.md` for the source datasets.

## Sample results

Mean validation R² of the 5-fold time-based cross-validation with the default settings:

| Model | DEU | JPN | USA |
|---|---|---|---|
| FiLMSeq2Seq | 0.965 | 0.997 | 0.990 |
| LSTM | 0.964 | 0.997 | 0.990 |
| Transformer | 0.965 | 0.997 | 0.989 |
| Random forest | 0.968 | 0.997 | 0.990 |
| XGBoost | 0.967 | 0.996 | 0.985 |

Projected change in mean city CO₂ from 2021 to 2050: DEU 0.0% (BAU), +0.1% (SSP1), 0.0% (SSP5); JPN −10.7%, −6.2%, −7.0%; USA −28.8%, −24.9%, −33.8%.

Because the sample is small, its results differ from those on the full dataset. To reproduce the paper, use the full dataset.

## Model comparison

The comparison models reported in the paper (Supplementary Fig. 6) run on the same data, folds and seed:

```bash
python pipeline/04_validation/baseline_lstm_time_cv.py
python pipeline/04_validation/baseline_transformer_time_cv.py
python pipeline/04_validation/baseline_random_forest_time_cv.py
python pipeline/04_validation/baseline_xgboost_time_cv.py
```

## Configuration

Edit the configuration block at the top of each script to change experiment settings (countries, scenarios, features, sequence length, prediction horizon, epochs, number of folds, MC Dropout samples, etc.). The scripts use the GPU when one is available; install the PyTorch build that matches your CUDA environment.

## Model

FiLMSeq2Seq is an LSTM encoder–decoder with Luong attention. A learned city embedding modulates the input features through FiLM (feature-wise linear modulation), so one model per country captures city-specific responses. Future features follow linear extrapolation (BAU) or a blend of SSP trajectories and linear trends (SSP1, SSP5). Uncertainty is estimated with Monte Carlo Dropout (20 samples, 5–95% interval).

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
├── visualization/                # Main-text and supplementary figures
└── docs/                         # Data, pipeline and figure documentation
```

Only `pipeline/03_projection` and `pipeline/04_validation` run on the sample. The other scripts need the original source data (city boundaries, gridded inputs, national inventories); `path_config.example.json` lists the required inputs, and `docs/pipeline.md` and `docs/figures.md` describe each step.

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
