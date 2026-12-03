"""Experiment: does the SciGlass+ supplement (strict mol% subset) improve property prediction?

Isolated: reads data/glasses.csv and data/supplement/*.csv, writes ONLY to
data/supplement/experiment/. It never writes data/trained_models.json, never changes the app.

Design (paired, same folds):
  * rows = patent glasses (data/glasses.csv, in_model_training) + SciGlass+ rows with
    basis_hint_strict == "mol%" (basis NOT confirmed by a human; this experiment tests whether it is worth confirming);
  * the same filters as train_glass_models.py (>=95 % known oxides, renormalise, SiO2 >= 35, physical window);
  * SciGlass+ rows whose composition equals a patent composition are dropped (no leakage);
  * folds = GroupKFold by patent / by DOI over all rows together;
  * model A: trained on the patent rows of the training folds only;
    model B: trained on patent + SciGlass+ rows of the training folds;
  * both predict the same held-out rows; R2 is reported for the held-out PATENT rows (the target domain)
    and for the held-out SciGlass+ rows.

Run: uv run --no-project --with numpy --with pandas python training/experiment_sgp_mol.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_glass_models as T  # noqa: E402

ROOT = HERE.parent
SUP = ROOT / "data" / "supplement"
OUT = SUP / "experiment"
PROPS = ["youngs_modulus_GPa", "density_g_cm3", "cte_10e7_per_C", "strain_point_C", "liquidus_temp_C"]
K = 5
# fold/model seed: python training/experiment_sgp_mol.py [seed] (default = train_glass_models.SEED)
SEED_USED = int(sys.argv[1]) if len(sys.argv) > 1 else T.SEED


def load_patents():
    df, info = T.load_dataset(str(ROOT / "data" / "glasses.csv"), 35.0, False)
    df = df.copy()
    df["src"] = "patent"
    return df


def load_sgp():
    d = pd.read_csv(SUP / "sciglassplus_clean.csv", low_memory=False)
    b = pd.read_csv(SUP / "sciglassplus_basis_by_doi.csv")[["doi", "basis_hint_strict"]]
    d = d[d["duplicate_of"].isna()].merge(b, on="doi", how="left")
    d = d[d["basis_hint_strict"] == "mol%"].copy()
    for o in T.OXIDES + T.EXTRA_OXIDES:
        d[f"{o}_mol"] = pd.to_numeric(d[o], errors="coerce").fillna(0.0) if o in d.columns else 0.0
    total = d[[f"{o}_mol" for o in T.OXIDES + T.EXTRA_OXIDES]].sum(axis=1)
    d = d[total >= 95.0].copy()
    total = total[d.index]
    for o in T.OXIDES + T.EXTRA_OXIDES:
        d[f"{o}_mol"] = d[f"{o}_mol"] / total * 100.0
    d = d[d["SiO2_mol"] >= 35.0].copy()
    d["publication_number"] = d["source_group"].astype(str)
    d["src"] = "sgp"
    return d


def key_of(X):
    return pd.Series(map(tuple, np.round(X[:, : len(T.OXIDES)], 1)))


def fit_predict(Xtr, ytr, Xte, seed):
    b, w = T.fit_ridge(Xtr, ytr, T.RIDGE_ALPHA)
    p_r = b + Xte @ w
    p_m = T.mlp_predict(T.fit_mlp(Xtr, ytr, seed), Xte)
    p_g = T.gbdt_predict(T.fit_gbdt(Xtr, ytr, seed)[0], Xte)
    return {"ridge": p_r, "mlp": p_m, "gbdt": p_g}


def ens(preds, w):
    return w[0] * preds["gbdt"] + w[1] * preds["mlp"] + w[2] * preds["ridge"]


def r2(y, p):
    return T.calc_metrics(y, p)[0] if len(y) > 2 else float("nan")


def mae(y, p):
    return float(np.mean(np.abs(y - p))) if len(y) else float("nan")


def main():
    pat, sgp = load_patents(), load_sgp()
    print(f"patent rows {len(pat)}, SciGlass+ strict-mol rows (after oxide/SiO2 filters) {len(sgp)}")
    Xp_all, Xs_all = T.build_features(pat), T.build_features(sgp)
    rows = []
    for prop in PROPS:
        lo, hi = T.PROPERTIES[prop][3], T.PROPERTIES[prop][4]
        okp = (pat[prop].notna() & pat[prop].between(lo, hi)).values
        oks = (sgp[prop].notna() & sgp[prop].between(lo, hi)).values if prop in sgp else np.zeros(len(sgp), bool)
        if okp.sum() < 20:
            print(f"skip {prop}: {okp.sum()} patent rows")
            continue
        sp = pat[okp]
        Xp, yp, gp, _ = T.dedupe(sp, prop, Xp_all[okp])
        sp2 = sgp[oks]
        Xs, ys, gs, _ = T.dedupe(sp2, prop, Xs_all[oks]) if oks.sum() else (np.zeros((0, Xp.shape[1])), np.zeros(0), np.array([]), 0)
        pat_keys = set(key_of(Xp))
        n_leak = 0
        if len(ys):
            keep = np.array([k not in pat_keys for k in key_of(Xs)])
            n_leak = int((~keep).sum())
            Xs, ys, gs = Xs[keep], ys[keep], gs[keep]
        X = np.vstack([Xp, Xs]) if len(ys) else Xp
        y = np.concatenate([yp, ys]) if len(ys) else yp
        g = np.concatenate([gp.astype(str), gs.astype(str)]) if len(ys) else gp.astype(str)
        is_pat = np.concatenate([np.ones(len(yp), bool), np.zeros(len(ys), bool)])
        folds = T.group_kfold(g, K, SEED_USED)
        predA = np.full(len(y), np.nan)  # model A, a dict of three arrays filled below
        A = {k: np.full(len(y), np.nan) for k in ("ridge", "mlp", "gbdt")}
        B = {k: np.full(len(y), np.nan) for k in ("ridge", "mlp", "gbdt")}
        for tr, va in folds:
            trp = tr[is_pat[tr]]
            if len(trp) < 20:
                continue
            pa = fit_predict(X[trp], y[trp], X[va], SEED_USED)
            pb = fit_predict(X[tr], y[tr], X[va], SEED_USED)
            for k in A:
                A[k][va], B[k][va] = pa[k], pb[k]
        m = ~np.isnan(A["gbdt"])
        mp = m & is_pat
        ms = m & ~is_pat
        wA = T.inverse_mse_weights(y[mp], {k: v[mp] for k, v in A.items()})
        wB = T.inverse_mse_weights(y[mp], {k: v[mp] for k, v in B.items()})
        eA, eB = ens(A, wA), ens(B, wB)
        row = {
            "property": prop,
            "n_patent": int(is_pat.sum()),
            "n_sgp_used": int((~is_pat).sum()),
            "sgp_dropped_same_composition": n_leak,
            "patent_groups": int(len(set(gp))),
            "sgp_groups": int(len(set(gs))) if len(ys) else 0,
            "R2_patent_A_patent_only": round(r2(y[mp], eA[mp]), 3),
            "R2_patent_B_plus_sgp": round(r2(y[mp], eB[mp]), 3),
            "MAE_patent_A": round(mae(y[mp], eA[mp]), 3),
            "MAE_patent_B": round(mae(y[mp], eB[mp]), 3),
            "R2_sgp_A_patent_only_model": round(r2(y[ms], eA[ms]), 3) if ms.sum() else float("nan"),
            "R2_sgp_B_plus_sgp": round(r2(y[ms], eB[ms]), 3) if ms.sum() else float("nan"),
            "MAE_sgp_A": round(mae(y[ms], eA[ms]), 3) if ms.sum() else float("nan"),
            "MAE_sgp_B": round(mae(y[ms], eB[ms]), 3) if ms.sum() else float("nan"),
        }
        row["delta_R2_patent"] = round(row["R2_patent_B_plus_sgp"] - row["R2_patent_A_patent_only"], 3)
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))
    res = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / f"sgp_mol_experiment_seed{SEED_USED}.csv", index=False)
    lines = [
        "# SciGlass+ (strict mol%) experiment",
        "",
        "Paired grouped CV (patent / DOI groups, 5 folds). A = patent rows only; B = patent + SciGlass+ rows.",
        "R2 on held-out PATENT rows is the target-domain result. SciGlass+ basis is NOT human-confirmed.",
        "Nothing here changes data/trained_models.json or the app.",
        "",
        "```",
        res.to_string(index=False),
        "```",
    ]
    (OUT / f"SGP_MOL_EXPERIMENT_seed{SEED_USED}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
