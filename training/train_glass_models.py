#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Glass Engineering Workbench - model training and Rust export (schema 3.1.0).

Trains GBDT + tanh-MLP + ridge ensembles on patent glass embodiments and writes
`data/trained_models.json` in exactly the layout `src/domain/design.rs` reads.

What is different from the 3.0 pipeline (see training/TRAINING_REPORT.md):
  * Cross-validation is GROUPED BY PATENT. Rows from one patent are near-copies of
    each other; plain random k-fold leaks them across folds and inflates R2.
    The random-k-fold R2 is still reported next to the grouped one so the
    inflation is visible.
  * Identical compositions are merged (median target) before any split.
  * Targets are never clipped. Rows are only dropped when the value is outside a
    wide physical-sanity window (unit errors). The observed training range is
    exported so the app can warn about extrapolation instead of silently clamping.
  * Ensemble weights come from the inverse out-of-fold MSE of the three models (no
    grid search on the reported metric).
  * Feature engineering mirrors `build_29_feature_vector` in design.rs, and
    compositions are renormalised to 100 mol% the way the app does at inference.
  * Rows reconstructed by difference ("Tier_2_Single_Oxide_Restored") are excluded
    by default; use --include-restored to keep them.
  * The 90th percentile of the grouped out-of-fold absolute error is exported
    (`cv_abs_err_q90`) so the app can show a real error band.

Usage (numpy + pandas only):
    uv run --no-project --with numpy --with pandas python training/train_glass_models.py
"""

import argparse
import datetime
import json
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

OXIDES = [
    "SiO2", "Al2O3", "B2O3", "MgO", "CaO", "SrO", "BaO", "ZnO", "Li2O", "Na2O",
    "K2O", "P2O5", "TiO2", "ZrO2", "SnO2", "Fe2O3", "Sb2O3", "As2O3", "La2O3", "Y2O3",
]
# Extra oxides present in the CSV; they count towards the total used for renormalisation.
EXTRA_OXIDES = ["GeO2", "CeO2"]
ENGINEERED = [
    "RO_total_mol", "R2O_total_mol", "network_former_sum_mol", "RO_over_Al2O3_mol",
    "MgO_over_RO_mol", "CaO_over_RO_mol", "SrO_plus_BaO_mol", "Al2O3_over_B2O3_mol",
    "excess_modifier_RO_R2O_minus_Al2O3_mol",
]
ALL_FEATURES = [f"{o}_mol" for o in OXIDES] + ENGINEERED

# key: (label_zh, label_en, unit, physical sanity low, physical sanity high)
PROPERTIES = {
    "strain_point_C": ("應變點", "Strain Point", "°C", 300.0, 1000.0),
    "anneal_point_C": ("退火點", "Annealing Point", "°C", 350.0, 1050.0),
    "softening_point_C": ("軟化點", "Softening Point", "°C", 500.0, 1300.0),
    "youngs_modulus_GPa": ("楊氏模數", "Young's Modulus", "GPa", 20.0, 200.0),
    "specific_modulus_GPa_cm3_g": ("比模數 (E/ρ)", "Specific Modulus", "GPa·cm³/g", 10.0, 60.0),
    "cte_10e7_per_C": ("熱膨脹係數 (CTE)", "Thermal Expansion (CTE)", "×10⁻⁷/°C", 5.0, 200.0),
    "density_g_cm3": ("密度", "Density", "g/cm³", 1.5, 6.0),
    "liquidus_temp_C": ("液相線溫度", "Liquidus Temperature", "°C", 600.0, 1800.0),
    "liquidus_viscosity_log10_P": ("液相線黏度 log10(P)", "Liquidus Viscosity log10(P)", "log10(P)", 0.0, 9.0),
    "melting_temp_T200P_C": ("熔融溫度 (200 P)", "Melting Temp (T at 200 P)", "°C", 1200.0, 2000.0),
}

GBDT_PARAMS = dict(n_estimators=65, learning_rate=0.08, max_depth=4, min_samples_leaf=4)
MLP_HIDDEN = 24
MLP_EPOCHS = 400
RIDGE_ALPHA = 2.5
SEED = 42


# ------------------------------------------------------------------------------
# Metrics and splits
# ------------------------------------------------------------------------------
def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, float]:
    resid = y_true - y_pred
    mae = float(np.mean(np.abs(resid)))
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else float("nan")
    return r2, mae, rmse


def random_kfold(n: int, k: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    perm = np.random.default_rng(seed).permutation(n)
    folds = np.array_split(perm, k)
    return [(np.concatenate([folds[j] for j in range(k) if j != i]), folds[i]) for i in range(k)]


def group_kfold(groups: np.ndarray, k: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Whole groups go to one fold; greedy balancing by group size."""
    rng = np.random.default_rng(seed)
    uniq, counts = np.unique(groups, return_counts=True)
    order = np.argsort(-counts + rng.random(len(counts)) * 1e-3)
    fold_of = {}
    load = np.zeros(k)
    for gi in order:
        f = int(np.argmin(load))
        fold_of[uniq[gi]] = f
        load[f] += counts[gi]
    fold_idx = np.array([fold_of[g] for g in groups])
    out = []
    for f in range(k):
        va = np.where(fold_idx == f)[0]
        tr = np.where(fold_idx != f)[0]
        if len(va) and len(tr):
            out.append((tr, va))
    return out


# ------------------------------------------------------------------------------
# Models
# ------------------------------------------------------------------------------
def fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> Tuple[float, np.ndarray]:
    x_mean = X.mean(axis=0)
    x_std = X.std(axis=0)
    safe = np.where(x_std < 1e-8, 1.0, x_std)
    Xs = (X - x_mean) / safe
    y_mean = float(np.mean(y))
    w_std = np.linalg.solve(Xs.T @ Xs + alpha * np.eye(X.shape[1]), Xs.T @ (y - y_mean))
    w_raw = np.where(x_std < 1e-8, 0.0, w_std / safe)
    return float(y_mean - np.dot(x_mean, w_raw)), w_raw


N_BINS = 24


def make_bins(X: np.ndarray) -> Tuple[List[np.ndarray], np.ndarray]:
    """Per-feature quantile edges plus the binned matrix (x <= edges[b] <=> bin <= b)."""
    edges, binned = [], np.zeros(X.shape, dtype=np.int32)
    for f in range(X.shape[1]):
        e = np.unique(np.round(np.quantile(X[:, f], np.linspace(0.04, 0.96, N_BINS)), 6))
        edges.append(e)
        binned[:, f] = np.searchsorted(e, X[:, f], side="left")
    return edges, binned


class CartTreeBuilder:
    """Histogram-based regression tree on gradients (same split semantics as the exported nodes)."""

    def __init__(self, max_depth: int, min_samples_leaf: int, l2_reg: float):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.l2_reg = l2_reg
        self.nodes: List[dict] = []

    def fit(self, binned: np.ndarray, edges: List[np.ndarray], grad: np.ndarray, gains: np.ndarray, cols: np.ndarray):
        self.nodes, self.edges, self.gains = [], edges, gains
        self._build(binned, grad, 0, cols)
        return self.nodes

    def _build(self, B, grad, depth, cols) -> int:
        idx = len(self.nodes)
        n = len(grad)
        self.nodes.append({"f": -1, "t": 0.0, "v": round(float(np.sum(grad) / (n + self.l2_reg)), 6), "l": -1, "r": -1})
        if depth >= self.max_depth or n < 2 * self.min_samples_leaf:
            return idx
        total = float(np.sum(grad))
        parent = total * total / (n + self.l2_reg)
        best_gain, best_f, best_b = 0.0, -1, -1
        for f in cols:
            e = self.edges[f]
            if len(e) == 0:
                continue
            nb = len(e) + 1
            gh = np.bincount(B[:, f], weights=grad, minlength=nb)
            ch = np.bincount(B[:, f], minlength=nb)
            gl = np.cumsum(gh)[:-1]
            nl = np.cumsum(ch)[:-1]
            nr = n - nl
            ok = (nl >= self.min_samples_leaf) & (nr >= self.min_samples_leaf)
            if not ok.any():
                continue
            gain = gl * gl / (nl + self.l2_reg) + (total - gl) ** 2 / (nr + self.l2_reg) - parent
            gain = np.where(ok, gain, -1.0)
            b = int(np.argmax(gain))
            if gain[b] > best_gain:
                best_gain, best_f, best_b = float(gain[b]), int(f), b
        if best_f < 0 or best_gain <= 1e-7:
            return idx
        left = B[:, best_f] <= best_b
        self.gains[best_f] += best_gain
        li = self._build(B[left], grad[left], depth + 1, cols)
        ri = self._build(B[~left], grad[~left], depth + 1, cols)
        self.nodes[idx].update({"f": best_f, "t": float(self.edges[best_f][best_b]), "l": li, "r": ri})
        return idx


def tree_predict(nodes: List[dict], X: np.ndarray) -> np.ndarray:
    out = np.empty(len(X))
    for i, row in enumerate(X):
        k = 0
        while nodes[k]["f"] >= 0:
            k = nodes[k]["l"] if row[nodes[k]["f"]] <= nodes[k]["t"] else nodes[k]["r"]
        out[i] = nodes[k]["v"]
    return out


def fit_gbdt(X: np.ndarray, y: np.ndarray, seed: int, subsample=0.85, colsample=0.85) -> Tuple[dict, np.ndarray]:
    rng = np.random.default_rng(seed)
    n, p = X.shape
    p_ = GBDT_PARAMS
    base = float(np.mean(y))
    pred = np.full(n, base)
    gains = np.zeros(p)
    trees = []
    edges, binned = make_bins(X)
    for _ in range(p_["n_estimators"]):
        resid = y - pred
        rows = rng.choice(n, size=max(min(n, 2 * p_["min_samples_leaf"] + 2), int(n * subsample)), replace=False)
        cols = np.sort(rng.choice(p, size=max(4, int(p * colsample)), replace=False))
        nodes = CartTreeBuilder(p_["max_depth"], p_["min_samples_leaf"], 1.2).fit(binned[rows], edges, resid[rows], gains, cols)
        trees.append(nodes)
        pred += p_["learning_rate"] * tree_predict(nodes, X)
    if gains.sum() > 0:
        gains = gains / gains.sum()
    model = {
        "base_score": round(base, 6),
        "learning_rate": p_["learning_rate"],
        "n_estimators": p_["n_estimators"],
        "max_depth": p_["max_depth"],
        "trees": trees,
    }
    return model, gains


def gbdt_predict(model: dict, X: np.ndarray) -> np.ndarray:
    out = np.full(len(X), model["base_score"])
    for nodes in model["trees"]:
        out += model["learning_rate"] * tree_predict(nodes, X)
    return out


def fit_mlp(X: np.ndarray, y: np.ndarray, seed: int, hidden=MLP_HIDDEN, epochs=MLP_EPOCHS, lr=0.015, wd=1e-3) -> dict:
    rng = np.random.default_rng(seed)
    n, p = X.shape
    x_mean = X.mean(axis=0)
    x_std = np.where(X.std(axis=0) < 1e-6, 1.0, X.std(axis=0))
    Xs = (X - x_mean) / x_std
    y_mean = float(np.mean(y))
    y_std = float(np.std(y)) if np.std(y) > 1e-6 else 1.0
    ys = ((y - y_mean) / y_std).reshape(-1, 1)
    W1 = rng.normal(0.0, np.sqrt(1.0 / p), size=(p, hidden))
    b1 = np.zeros(hidden)
    W2 = rng.normal(0.0, np.sqrt(1.0 / hidden), size=(hidden, 1))
    b2 = np.zeros(1)
    state = [(np.zeros_like(a), np.zeros_like(a)) for a in (W1, b1, W2, b2)]
    for t in range(1, epochs + 1):
        a1 = np.tanh(Xs @ W1 + b1)
        err = (a1 @ W2 + b2 - ys) * (2.0 / n)
        dW2 = a1.T @ err + wd * W2
        db2 = err.sum(axis=0)
        dz1 = (err @ W2.T) * (1.0 - a1 * a1)
        dW1 = Xs.T @ dz1 + wd * W1
        db1 = dz1.sum(axis=0)
        for k, (param, grad) in enumerate(zip((W1, b1, W2, b2), (dW1, db1, dW2, db2))):
            m, v = state[k]
            m[:] = 0.9 * m + 0.1 * grad
            v[:] = 0.999 * v + 0.001 * grad * grad
            param -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return {
        "x_mean": [round(float(v), 6) for v in x_mean],
        "x_std": [round(float(v), 6) for v in x_std],
        "y_mean": round(y_mean, 6),
        "y_std": round(y_std, 6),
        # layout [input][hidden], which is what eval_mlp in design.rs indexes
        "w1": [[round(float(v), 6) for v in row] for row in W1],
        "b1": [round(float(v), 6) for v in b1],
        "w2": [round(float(v), 6) for v in W2.flatten()],
        "b2": round(float(b2[0]), 6),
    }


def mlp_predict(m: dict, X: np.ndarray) -> np.ndarray:
    Xs = (X - np.array(m["x_mean"])) / np.array(m["x_std"])
    a1 = np.tanh(Xs @ np.array(m["w1"]) + np.array(m["b1"]))
    return (a1 @ np.array(m["w2"]) + m["b2"]) * m["y_std"] + m["y_mean"]


# ------------------------------------------------------------------------------
# Data
# ------------------------------------------------------------------------------
def build_features(df: pd.DataFrame) -> np.ndarray:
    g = lambda o: df[f"{o}_mol"].values.astype(float)
    ro = g("MgO") + g("CaO") + g("SrO") + g("BaO")
    r2o = g("Li2O") + g("Na2O") + g("K2O")
    al, b = g("Al2O3"), g("B2O3")
    eng = [
        ro,
        r2o,
        g("SiO2") + al + b + g("P2O5"),
        np.where(al > 0.1, ro / np.where(al > 0.1, al, 1.0), 0.0),
        np.where(ro > 0.1, g("MgO") / np.where(ro > 0.1, ro, 1.0), 0.0),
        np.where(ro > 0.1, g("CaO") / np.where(ro > 0.1, ro, 1.0), 0.0),
        g("SrO") + g("BaO"),
        np.where(b > 0.1, al / np.where(b > 0.1, b, 1.0), 25.0),
        ro + r2o - al,
    ]
    return np.column_stack([g(o) for o in OXIDES] + eng)


def load_dataset(path: str, min_sio2: float, include_restored: bool) -> Tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(path)
    info = {"rows_in_csv": int(len(raw))}
    df = raw.copy()
    # Canonical data/glasses.csv: group by patent (internal references by their own id) and
    # honour the in_model_training flag (rows added later stay out until retraining is intended).
    if "source_group" in df.columns:
        df["publication_number"] = df["source_group"].fillna(df["glass_id"]).astype(str)
    if "in_model_training" in df.columns:
        keep = df["in_model_training"].astype(str).str.lower().isin(["true", "1"])
        info["excluded_not_in_model_training"] = int((~keep).sum())
        df = df[keep]
    if not include_restored and "quality_tier" in df.columns:
        mask = df["quality_tier"].astype(str).str.contains("Restored", case=False)
        info["excluded_restored_rows"] = int(mask.sum())
        df = df[~mask]
    for o in OXIDES + EXTRA_OXIDES:
        col = f"{o}_mol"
        df[col] = df[col].fillna(0.0) if col in df.columns else 0.0
    total = df[[f"{o}_mol" for o in OXIDES + EXTRA_OXIDES]].sum(axis=1)
    info["excluded_mol_sum_below_95"] = int((total < 95.0).sum())
    df = df[total >= 95.0].copy()
    total = total[df.index]
    for o in OXIDES + EXTRA_OXIDES:  # same renormalisation the app applies at inference
        df[f"{o}_mol"] = df[f"{o}_mol"] / total * 100.0
    before = len(df)
    df = df[df["SiO2_mol"] >= min_sio2].copy()
    info["excluded_low_sio2"] = int(before - len(df))
    info["rows_used"] = int(len(df))
    return df, info


def dedupe(sub: pd.DataFrame, prop: str, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    key = pd.Series(map(tuple, np.round(X[:, : len(OXIDES)], 1)))
    work = pd.DataFrame({"key": key.values, "y": sub[prop].values, "g": sub["publication_number"].astype(str).values})
    work["i"] = np.arange(len(work))
    agg = work.groupby("key", sort=False).agg(y=("y", "median"), g=("g", "first"), i=("i", "first"))
    return X[agg["i"].values], agg["y"].values.astype(float), agg["g"].values, len(work) - len(agg)


def oof_predictions(X, y, splits, seed):
    oof = {k: np.full(len(y), np.nan) for k in ("ridge", "mlp", "gbdt")}
    for tr, va in splits:
        b, w = fit_ridge(X[tr], y[tr], RIDGE_ALPHA)
        oof["ridge"][va] = b + X[va] @ w
        oof["mlp"][va] = mlp_predict(fit_mlp(X[tr], y[tr], seed), X[va])
        oof["gbdt"][va] = gbdt_predict(fit_gbdt(X[tr], y[tr], seed)[0], X[va])
    return oof


def inverse_mse_weights(y, oof) -> Tuple[float, float, float]:
    mse = {k: float(np.mean((y - v) ** 2)) + 1e-9 for k, v in oof.items()}
    inv = {k: 1.0 / v for k, v in mse.items()}
    s = sum(inv.values())
    wg, wm = round(inv["gbdt"] / s, 2), round(inv["mlp"] / s, 2)
    return wg, wm, round(1.0 - wg - wm, 2)


def run(args):
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    df, info = load_dataset(args.data, args.min_sio2, args.include_restored)
    print(f"[Data] {info}")
    X_all = build_features(df)
    models: Dict[str, dict] = {}
    rows_report = []
    used_masks = []

    for prop, (zh, en, unit, lo, hi) in PROPERTIES.items():
        if prop not in df.columns:
            print(f"  skip {prop}: column missing")
            continue
        valid = df[prop].notna() & df[prop].between(lo, hi)
        dropped_invalid = int(df[prop].notna().sum() - valid.sum())
        sub = df[valid]
        if len(sub) < 20:
            print(f"  skip {prop}: only {len(sub)} usable rows")
            continue
        X, y, groups, n_dup = dedupe(sub, prop, X_all[valid.values])
        n_groups = len(np.unique(groups))
        grouped_ok = n_groups >= 3
        k = min(5, n_groups) if grouped_ok else 5
        # With fewer than 3 source patents a grouped split is impossible. The model is still
        # exported (the app needs a value) but flagged cv_valid=false: its metric is NOT a
        # generalisation estimate and the app must not use it as a hard design constraint.
        splits = group_kfold(groups, k, SEED) if grouped_ok else random_kfold(len(y), 5, SEED)
        oof_g = oof_predictions(X, y, splits, SEED)
        wg, wm, wr = inverse_mse_weights(y, oof_g)
        ens = wg * oof_g["gbdt"] + wm * oof_g["mlp"] + wr * oof_g["ridge"]
        r2, mae, rmse = calc_metrics(y, ens)
        parts = {n: calc_metrics(y, oof_g[n])[0] for n in oof_g}
        err_q90 = float(np.quantile(np.abs(y - ens), 0.90))

        if grouped_ok:
            oof_r = oof_predictions(X, y, random_kfold(len(y), 5, SEED), SEED)
            r2_rand = calc_metrics(y, wg * oof_r["gbdt"] + wm * oof_r["mlp"] + wr * oof_r["ridge"])[0]
        else:
            r2_rand = r2

        b_r, w_r = fit_ridge(X, y, RIDGE_ALPHA)
        final_mlp = fit_mlp(X, y, SEED)
        final_gbdt, gains = fit_gbdt(X, y, SEED)
        order = np.argsort(gains)[::-1]
        importances = [{"feature": ALL_FEATURES[i], "importance": round(float(gains[i]), 4)} for i in order[:10]]

        models[prop] = {
            "label_zh": zh, "label_en": en, "unit": unit,
            "n_samples": int(len(y)),
            "n_patent_groups": int(n_groups),
            "cv_valid": bool(grouped_ok),
            "cv_scheme": (
                f"GroupKFold(patent) k={k}, identical compositions merged"
                if grouped_ok
                else f"random 5-fold only: {n_groups} source patent(s), NOT a generalisation estimate"
            ),
            "cv_r2_ensemble": round(r2, 4),
            "cv_r2_gbdt": round(parts["gbdt"], 4),
            "cv_r2_mlp": round(parts["mlp"], 4),
            "cv_r2_ridge": round(parts["ridge"], 4),
            "cv_r2_random_kfold": round(r2_rand, 4),
            "cv_mae": round(mae, 3),
            "cv_rmse": round(rmse, 3),
            "cv_abs_err_q90": round(err_q90, 3),
            "train_min": round(float(y.min()), 4),
            "train_max": round(float(y.max()), 4),
            "ensemble_weights": [wg, wm, wr],
            "feature_importances": importances,
            "ridge": {"intercept": round(b_r, 6), "weights": [round(float(w), 6) for w in w_r]},
            "mlp": final_mlp,
            "gbdt": final_gbdt,
        }
        used_masks.append(valid.values)
        rows_report.append({
            "property": prop, "unit": unit, "cv_valid": bool(grouped_ok),
            "n_unique_compositions": int(len(y)), "n_patents": int(n_groups),
            "merged_duplicates": int(n_dup), "dropped_out_of_physical_range": dropped_invalid,
            "r2_grouped_cv": round(r2, 4), "r2_random_kfold": round(r2_rand, 4),
            "r2_inflation": round(r2_rand - r2, 4), "mae": round(mae, 3), "rmse": round(rmse, 3),
            "abs_err_q90": round(err_q90, 3), "train_min": round(float(y.min()), 3), "train_max": round(float(y.max()), 3),
            "weights_gbdt_mlp_ridge": f"{wg:.2f}/{wm:.2f}/{wr:.2f}",
            "top_3_features": ", ".join(f"{i['feature']}({i['importance']:.2f})" for i in importances[:3]),
        })
        print(f"  {prop:28s} n={len(y):4d} patents={n_groups:3d} grouped R2={r2:6.3f} (random-kfold {r2_rand:6.3f}) MAE={mae:.2f} {unit}")

    any_used = np.any(np.vstack(used_masks), axis=0) if used_masks else np.zeros(len(df), bool)
    feature_ranges = {
        name: [round(float(X_all[any_used, i].min()), 4), round(float(X_all[any_used, i].max()), 4)]
        for i, name in enumerate(ALL_FEATURES)
    }
    today = datetime.date.today().isoformat()
    payload = {
        "schema_version": "3.1.0",
        "generated_at": today,
        "description": (
            f"GBDT + Tanh MLP + Ridge ensembles trained on {int(any_used.sum())} patent embodiments "
            f"({df.loc[any_used, 'publication_number'].nunique()} patents); metrics are patent-grouped CV."
        ),
        "dataset_rows": int(any_used.sum()),
        "data_source_csv": os.path.basename(args.data),
        "data_filter": info,
        "oxide_features_mol": [f"{o}_mol" for o in OXIDES],
        "engineered_features": ENGINEERED,
        "all_features": ALL_FEATURES,
        "feature_ranges": feature_ranges,
        "models": models,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_models)), exist_ok=True)
    with open(args.out_models, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
    print(f"[Export] {args.out_models} ({os.path.getsize(args.out_models) / 1024:.0f} KB)")

    rep = pd.DataFrame(rows_report)
    rep.to_csv(args.out_cv, index=False, encoding="utf-8-sig")
    print(f"[Export] {args.out_cv}")
    write_markdown(args.out_md, rep, info, payload)
    print(f"[Export] {args.out_md}")


def write_markdown(path: str, rep: pd.DataFrame, info: dict, payload: dict):
    lines = [
        "# Training report (auto-generated)",
        "",
        f"- generated: {payload['generated_at']}  schema: {payload['schema_version']}",
        f"- data filter: `{json.dumps(info, ensure_ascii=False)}`",
        f"- rows used by at least one model: {payload['dataset_rows']}",
        "- CV: GroupKFold by patent after merging identical compositions. `random k-fold` is shown only to quantify leakage.",
        "- Ensemble weights = inverse out-of-fold MSE (no metric-driven grid search).",
        "",
        "| property | unit | n | patents | R² grouped | R² random | inflation | MAE | RMSE | abs err p90 | train range |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rep.itertuples():
        flag = "" if r.cv_valid else " ⚠ single-patent, not validated"
        lines.append(
            f"| {r.property}{flag} | {r.unit} | {r.n_unique_compositions} | {r.n_patents} | {r.r2_grouped_cv:.3f} | "
            f"{r.r2_random_kfold:.3f} | {r.r2_inflation:+.3f} | {r.mae} | {r.rmse} | {r.abs_err_q90} | "
            f"{r.train_min}–{r.train_max} |"
        )
    lines += [
        "",
        "Read the grouped R² as the honest estimate for a composition from a patent the model has not seen.",
        "A value below ~0.5 means the property should not be used as a hard design constraint.",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train glass property ensembles and export for Rust")
    ap.add_argument("--data", default="data/glasses.csv")
    ap.add_argument("--out-models", default="data/trained_models.json")
    ap.add_argument("--out-cv", default="training/cv_metrics_report.csv")
    ap.add_argument("--out-md", default="training/TRAINING_REPORT.md")
    ap.add_argument("--min-sio2", type=float, default=35.0)
    ap.add_argument("--include-restored", action="store_true")
    run(ap.parse_args())
