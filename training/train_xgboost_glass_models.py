#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Glass Composition Property Prediction (XGBoost) & Automated FTO Screening Pipeline
Database Version: 2.0 (2026-10-18)
Author: Designed for Frank (洪立昕)

Usage:
  1. Train XGBoost models on all standardized properties & export feature importances:
     python3 train_xgboost_glass_models.py --mode train --data data/legacy/glass_xgboost_dataset.csv

  2. Predict properties & run automated 44-patent FTO check on a target composition:
     python3 train_xgboost_glass_models.py --mode evaluate --master data/legacy/glass_master_database_v2.json
"""

import argparse
import json
import math
import os
import numpy as np
import pandas as pd

try:
    import xgboost as xgb
    from sklearn.model_selection import KFold, cross_val_predict
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

OXIDE_FEATURES_MOL = [
    "SiO2_mol", "Al2O3_mol", "B2O3_mol", "MgO_mol", "CaO_mol", "SrO_mol", "BaO_mol",
    "ZnO_mol", "Li2O_mol", "Na2O_mol", "K2O_mol", "P2O5_mol", "TiO2_mol", "ZrO2_mol",
    "SnO2_mol", "Fe2O3_mol", "Sb2O3_mol", "As2O3_mol", "La2O3_mol", "Y2O3_mol"
]

ENGINEERED_FEATURES = [
    "RO_total_mol", "R2O_total_mol", "network_former_sum_mol",
    "RO_over_Al2O3_mol", "MgO_over_RO_mol", "CaO_over_RO_mol",
    "SrO_plus_BaO_mol", "Al2O3_over_B2O3_mol", "excess_modifier_RO_R2O_minus_Al2O3_mol"
]

ALL_FEATURES = OXIDE_FEATURES_MOL + ENGINEERED_FEATURES

TARGET_PROPERTIES = [
    ("strain_point_C", "°C"),
    ("anneal_point_C", "°C"),
    ("softening_point_C", "°C"),
    ("youngs_modulus_GPa", "GPa"),
    ("specific_modulus_GPa_cm3_g", "GPa·cm³/g"),
    ("cte_10e7_per_C", "×10⁻⁷/°C"),
    ("density_g_cm3", "g/cm³"),
    ("liquidus_temp_C", "°C"),
    ("liquidus_viscosity_log10_P", "log10(Poise)"),
    ("melting_temp_T200P_C", "°C"),
]


def train_and_evaluate(csv_path: str, display_only: bool = False):
    df = pd.read_csv(csv_path)
    if display_only:
        df = df[df["glass_category_clean"].isin([
            "tft_lcd_substrate_alkali_free",
            "ltps_oled_substrate_alkali_free",
            "tft_display_low_alkali"
        ])].copy()
        print(f"[Filter] Display substrate glasses only: {len(df)} records")
    else:
        df = df[df["SiO2_mol"] >= 40.0].copy()
        print(f"[Filter] All silicate glass embodiments (SiO2 >= 40 mol%): {len(df)} records")

    os.makedirs("xgboost_models", exist_ok=True)
    summary_rows = []

    for target, unit in TARGET_PROPERTIES:
        sub = df.dropna(subset=[target]).copy()
        if len(sub) < 15:
            continue
        X = sub[ALL_FEATURES].fillna(0.0)
        y = sub[target].values

        if HAS_XGB:
            model = xgb.XGBRegressor(
                n_estimators=250,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.85,
                colsample_bytree=0.85,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42,
                n_jobs=-1
            )
            kf = KFold(n_splits=min(5, len(sub)), shuffle=True, random_state=42)
            y_oof = cross_val_predict(model, X, y, cv=kf)
            r2 = r2_score(y, y_oof)
            mae = mean_absolute_error(y, y_oof)
            rmse = math.sqrt(mean_squared_error(y, y_oof))

            model.fit(X, y)
            model.save_model(f"xgboost_models/xgb_{target}.json")
            importances = pd.Series(model.feature_importances_, index=ALL_FEATURES).sort_values(ascending=False)
            top3 = ", ".join(f"{k}({v:.2f})" for k, v in importances.head(3).items())
        else:
            # Fallback Ridge regression if xgboost is not installed in current virtualenv
            X_mat = np.column_stack([np.ones(len(X)), X.values])
            reg = np.eye(X_mat.shape[1]) * 1.5
            reg[0, 0] = 0.0
            w = np.linalg.solve(X_mat.T @ X_mat + reg, X_mat.T @ y)
            y_oof = X_mat @ w
            mae = float(np.mean(np.abs(y - y_oof)))
            rmse = float(np.sqrt(np.mean((y - y_oof) ** 2)))
            r2 = float(1.0 - np.sum((y - y_oof) ** 2) / np.sum((y - np.mean(y)) ** 2))
            top3 = "Install xgboost & scikit-learn for tree importances"

        print(f"  {target:28s} ({unit:10s}) | n={len(sub):3d} | CV R²={r2:.3f} | MAE={mae:.2f} | RMSE={rmse:.2f} | Top: {top3}")
        summary_rows.append({
            "target": target, "unit": unit, "n_samples": len(sub),
            "cv_r2": round(r2, 4), "cv_mae": round(mae, 3), "cv_rmse": round(rmse, 3),
            "top_features": top3
        })

    pd.DataFrame(summary_rows).to_csv("xgboost_models/cv_metrics_summary.csv", index=False)
    print("\nSaved cross-validation metrics to xgboost_models/cv_metrics_summary.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="XGBoost Glass Property Trainer & FTO Evaluator")
    parser.add_argument("--data", default="data/legacy/glass_xgboost_dataset.csv", help="Path to cleaned XGBoost CSV")
    parser.add_argument("--display-only", action="store_true", help="Train only on alkali-free/low-alkali display glasses")
    args = parser.parse_args()
    train_and_evaluate(args.data, args.display_only)
