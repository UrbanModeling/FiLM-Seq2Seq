# Figure-to-code map

Several manuscript figures are composites assembled from the panel scripts below.

## Main figures

| Figure | Content | Scripts |
|---|---|---|
| Fig. 1 | Research methodology | Conceptual workflow; model implementation is in `pipeline/` |
| Fig. 2 | Annex I city typologies | `fig02a_typology_3d.py`, `fig02b_typology_distributions.py`, `fig02c_typology_map.py`, `fig02d_country_composition.py` |
| Fig. 3 | Total, typology, and country trajectories | `fig03a_total_trajectories.py`, `fig03b_typology_trajectories.py` |
| Fig. 4 | Spatial change and scenario comparison | `fig04a_emission_change_map.py`, `fig04_emission_distribution.py`, `fig04_typology_reductions.py`, `fig04_scenario_totals.py` |
| Fig. 5 | Per-capita emissions | `fig05_country_per_capita.py`, `fig05_typology_per_capita_change.py` |

## Supplementary figures

| Supplementary figure | Content | Script |
|---|---|---|
| Supplementary Data Fig. 1 | Geographic typology distribution | `supp_fig01_typology_map.py` |
| Supplementary Data Fig. 2 | Country-level reductions in 2021–2035, 2036–2050, and 2021–2050 | `supp_fig02_prepare_country_metrics.py`, `supp_fig02_country_reductions.py` |
| Supplementary Data Fig. 3 | Feature ablation by country | `supp_fig03_feature_ablation.py` |
| Supplementary Data Fig. 4 | National/city ranking and Zipf relationship | `supp_fig04_zipf.py` |
| Supplementary Data Fig. 5 | Silhouette analysis | `supp_fig05_silhouette.py` |
| Supplementary Data Fig. 6 | Five-model validation comparison | `supp_fig06_model_validation.py` |

`supp_fig06_model_validation.py` includes FiLMSeq2Seq, LSTM, Random Forest,
XGBoost, and Transformer panels with a common density normalization.
