# Training report (auto-generated)

- generated: 2026-12-03  schema: 3.1.0
- data filter: `{"rows_in_csv": 524, "excluded_not_in_model_training": 0, "excluded_restored_rows": 33, "excluded_mol_sum_below_95": 10, "excluded_low_sio2": 0, "rows_used": 481}`
- rows used by at least one model: 217
- CV: GroupKFold by patent after merging identical compositions. `random k-fold` is shown only to quantify leakage.
- Ensemble weights = inverse out-of-fold MSE (no metric-driven grid search).

| property | unit | n | patents | R² grouped | R² random | inflation | MAE | RMSE | abs err p90 | train range |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| strain_point_C | °C | 95 | 14 | 0.524 | 0.610 | +0.086 | 14.596 | 18.202 | 29.013 | 641.0–752.0 |
| anneal_point_C ⚠ single-patent, not validated | °C | 25 | 1 | -0.196 | -0.196 | +0.000 | 14.296 | 17.301 | 26.888 | 705.0–775.0 |
| softening_point_C ⚠ single-patent, not validated | °C | 25 | 1 | -0.509 | -0.509 | +0.000 | 18.663 | 22.86 | 38.46 | 943.0–1017.0 |
| youngs_modulus_GPa | GPa | 65 | 14 | 0.413 | 0.760 | +0.347 | 2.911 | 3.959 | 5.959 | 67.78–92.3 |
| specific_modulus_GPa_cm3_g | GPa·cm³/g | 60 | 13 | 0.414 | 0.373 | -0.041 | 0.891 | 1.111 | 1.644 | 27.97–34.63 |
| cte_10e7_per_C | ×10⁻⁷/°C | 155 | 20 | 0.930 | 0.963 | +0.033 | 1.976 | 2.918 | 4.526 | 27.6–109.5 |
| density_g_cm3 | g/cm³ | 186 | 19 | 0.444 | 0.699 | +0.255 | 0.059 | 0.093 | 0.11 | 2.251–3.065 |
| liquidus_temp_C | °C | 64 | 6 | -0.170 | -0.388 | -0.218 | 29.259 | 36.589 | 54.695 | 1034.0–1234.0 |
| liquidus_viscosity_log10_P | log10(P) | 55 | 4 | -0.513 | -0.123 | +0.390 | 0.238 | 0.295 | 0.485 | 4.505–5.765 |
| melting_temp_T200P_C | °C | 35 | 3 | -1.673 | -1.052 | +0.622 | 58.935 | 66.652 | 101.557 | 1547.0–1729.0 |

Read the grouped R² as the honest estimate for a composition from a patent the model has not seen.
A value below ~0.5 means the property should not be used as a hard design constraint.
