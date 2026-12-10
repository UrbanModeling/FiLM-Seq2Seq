# Data inventory

The code expects the following logical inputs. Distribution rights and download
instructions should be checked with the original providers before public release.

| Input | Role | Typical fields |
|---|---|---|
| City boundaries | Spatial analysis units | `UID`, geometry, country code |
| UNFCCC national CO2 inventory | Historical national totals | country, year, CO2 |
| Nighttime lights | Spatial allocation/economic-intensity indicator | `UID`, year, light intensity |
| Gridded GDP | Projection feature | `UID`, year, GDP |
| Gridded population | Projection feature | `UID`, year, population |
| MODIS land use | Projection features | built-up, cropland, forest area |
| Building height | Typology feature | mean/standard deviation of height |
| SSP projections | Future socioeconomic pathways | GDP, population, land use, SSP CO2 |

The principal modeling table contains at least:

```text
UID, GID_0, year, co2, gdp, pop,
builtup_area, cropland_area, forest_area, ssp_co2
```

Typology and final-result tables additionally contain `cluster`, while scenario
outputs contain `scenario`, `co2_mu`, uncertainty bounds, and projected features.

Large CSV files, shapefiles, and licensed source datasets are excluded through
`.gitignore`.

