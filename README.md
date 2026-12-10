# FiLM-Seq2Seq: Heterogeneous Urban Decarbonization Pathways

Code for the paper **[Heterogeneous urban decarbonization pathways revealed by typological and machine learning frameworks: A global analysis across Annex I cities](https://doi.org/10.1016/j.uclim.2026.103160)**, *Urban Climate*, 70, 103160 (2026).

Cities are central to global climate mitigation, yet existing projections often rely on coarse-grained assessment models that overlook the interplay between urban typology and socioeconomic dynamics. We combine typological clustering with a context-aware deep learning model (FiLMSeq2Seq) to project CO₂ emissions for 46,833 cities in 42 Annex I countries through 2050 under Shared Socioeconomic Pathways.

## Quick start

```bash
pip install -r requirements.txt
python pipeline/03_projection/filmseq2seq_ssp_projection.py   # BAU / SSP1 / SSP5 projections with MC Dropout
python pipeline/04_validation/filmseq2seq_time_cv.py          # 5-fold time-based CV of FiLMSeq2Seq
```

This runs on the bundled sample. Results are saved to `output/projection/` and `output/validation/`.
The comparison models run the same way:

```bash
python pipeline/04_validation/baseline_lstm_time_cv.py
python pipeline/04_validation/baseline_transformer_time_cv.py
python pipeline/04_validation/baseline_random_forest_time_cv.py
python pipeline/04_validation/baseline_xgboost_time_cv.py
```

Install the PyTorch build that matches your CUDA environment; the scripts use the GPU when one is available.

## Data

- **Sample** (`data/sample/`):
  - `city_sample.csv`: 150 randomly selected cities (50 each from the USA, Japan and Germany), 2001–2020, with the five projection features (`gdp`, `pop`, `builtup_area`, `cropland_area`, `forest_area`), the downscaled UNFCCC target `co2`, the SSP-based `ssp_co2` used in validation, and the urban typology label `cluster`.
  - `ssp_sample.csv`: SSP1–SSP5 trajectories of the five features, 2005–2100 (`Year, Variable, Scenario, Value`).
- **Full dataset**: place it at `data/raw/city_data.csv` (and `data/raw/ssp_data.csv`); the scripts use it automatically instead of the sample. All 42 countries in `COUNTRY_CODES` are then processed.

Units: `co2` and `ssp_co2` in t CO₂, land-use areas in km². SSP trajectories are applied as ratios relative to 2020, so their units do not need to match the city data.
See `docs/data.md` for the source datasets.

## Sample results

Validation: mean validation R² of the 5-fold time-based CV (`pipeline/04_validation`), default settings, seed 0:

| Model | DEU | JPN | USA |
|---|---|---|---|
| FiLMSeq2Seq | 0.965 | 0.997 | 0.990 |
| LSTM | 0.964 | 0.997 | 0.990 |
| Transformer | 0.965 | 0.997 | 0.989 |
| Random forest | 0.968 | 0.997 | 0.990 |
| XGBoost | 0.967 | 0.996 | 0.985 |

Projection (`pipeline/03_projection`): FiLMSeq2Seq validation R² and change in mean city CO₂ from 2021 to 2050:

| Country | Val R² | BAU | SSP1 | SSP5 |
|---|---|---|---|---|
| DEU | 0.930 | 0.0% | +0.1% | 0.0% |
| JPN | 0.993 | -10.7% | -6.2% | -7.0% |
| USA | 0.990 | -28.8% | -24.9% | -33.8% |

Because the sample is small, its results differ from those on the full dataset. To reproduce the paper, use the full dataset.

## Full pipeline

```text
pipeline/
  01_preprocessing/   Data preparation and emission downscaling
  02_typology/        Urban typology clustering (K-means, k = 5)
  03_projection/      FiLMSeq2Seq SSP/BAU projections with MC Dropout
  04_validation/      Time-based CV of FiLMSeq2Seq and comparison models
analysis/             Statistical and ablation analyses
visualization/
  main_figures/       Main-text figures
  supplementary_figures/  Supplementary figures
data/sample/          Bundled sample data
docs/                 Data, pipeline, and figure documentation
```

`pipeline/03_projection` and `pipeline/04_validation` run on the sample out of the box. The preprocessing, typology, analysis and figure scripts need the original source data (city boundaries, gridded inputs, national inventories); put the inputs under `data/raw/` or edit the paths in the configuration block at the top of each script. Paths are relative to the repository root, so run scripts from there. `path_config.example.json` lists the required inputs. See `docs/pipeline.md` and `docs/figures.md` for details. GeoPandas and its geospatial dependencies are required for map figures.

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
