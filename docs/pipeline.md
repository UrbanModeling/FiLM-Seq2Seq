# Pipeline

## 1. Preprocessing

The preprocessing scripts combine gridded socioeconomic, land-use, nighttime
light, and city-boundary data; harmonize units; and allocate national UNFCCC
emissions to cities. Run only the steps required for the available source data.

Suggested order:

1. `convert_ssp_units.py`
2. `downscale_ssp_co2.py`
3. `convert_historical_units.py`
4. `clean_merged_city_data.py`
5. `downscale_unfccc_co2.py`
6. `replace_gdp_population.py` when updated GDP/population projections are used

## 2. Urban typology

- `select_cluster_count.py`: evaluates candidate values of k using silhouette
  scores.
- `fit_city_typologies.py`: standardizes typology features and fits K-means.
- `merge_typology_labels.py`: attaches the resulting labels to projection data.

The manuscript uses five types based on horizontal expansion, nighttime-light
change, and building-height deviation.

## 3. Projection

`filmseq2seq_ssp_projection.py` contains the context-aware FiLMSeq2Seq model,
Monte Carlo Dropout uncertainty estimation, and SSP/BAU extrapolation workflow.
Review the configuration block before execution, particularly input filenames,
country list, sequence lengths, output directories, and device selection.

## 4. Validation and comparison models

- `filmseq2seq_time_cv.py`
- `baseline_lstm_time_cv.py`
- `baseline_random_forest_time_cv.py`
- `baseline_xgboost_time_cv.py`
- `baseline_transformer_time_cv.py`

All scripts use historical windows and export city-level predictions plus R2 and
RMSE summaries. For a fair comparison, point every script to the same prepared
CSV and keep sequence length, prediction horizon, folds, and random seed fixed.

