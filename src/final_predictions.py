"""Fit the final models with their tuned settings on TRAIN and save their predicted probabilities.

Run from the repo root:
    python -m src.final_predictions                   # validation predictions for all six models (about 10 minutes)
    python -m src.final_predictions --models lr rf    # only these models; the others stay as they are in the file
    python -m src.final_predictions --include-test    # ALSO save the 2025 test predictions: do this ONCE, at the very end

Models: lr (logistic regression), rf (random forest), xgb, lgb, cb (CatBoost with native categoricals),
nn (neural network). Settings come from the tuning results already in reports/results/. Every model is fitted on
TRAIN (2014-2022); boosting models and the network stop early on VALIDATION (2023-2024), exactly as in the tuning
runs, so the validation numbers match them. The test year is only predicted when --include-test is given, and
nothing here scores it.

Output: reports/results/predictions_validation.csv (and predictions_test.csv): one row per strike, with the label
`y`, a few columns used later for slice analysis, and one column `prob_<model>` per model.
"""
import argparse
import json
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.boosting_tuning import _make_catboost_model, _make_lgb_model, _make_xgb_model
from src.classical_tuning import fit_lr, fit_rf
from src.data_loading import ROOT, load_raw, make_target
from src.evaluation import sanitize_feature_names
from src.preprocessing import BINARY, HIGH_CARD, LOW_CARD, NUMERIC, add_features, make_matrices
from src.splits import assign_split, load_split_data

RESULTS_DIR = ROOT / "reports" / "results"
SEED = 42
ALL_MODELS = ["lr", "rf", "xgb", "lgb", "cb", "nn"]
META_COLS = ["INCIDENT_YEAR", "SIZE", "PHASE_OF_FLIGHT", "FAAREGION", "STATE", "AC_MASS", "SPECIES"]


def _json(name):
    path = RESULTS_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run the matching tuning script first.")
    return json.loads(path.read_text())


def _meta(scheme):
    """Label and slice columns for the validation and test rows, in the same order the models see them."""
    df = load_raw()
    df["target"] = make_target(df)
    split = assign_split(df, scheme, SEED)
    out = {}
    for name in ("validation", "test"):
        m = df.loc[split == name, META_COLS].copy()
        m.insert(0, "y", df.loc[split == name, "target"].to_numpy(dtype=int))
        out[name] = m
    return out


def _catboost_frame(X_raw):
    """Same preparation as src.boosting._prepare_catboost_native, for any split."""
    cat_cols = LOW_CARD + HIGH_CARD
    X = add_features(X_raw)[NUMERIC + cat_cols + BINARY].copy()
    for col in cat_cols:
        X[col] = X[col].astype(object).where(X[col].notna(), "(blank)").astype(str)
    return X, cat_cols


def predict_models(models, scheme, include_test, nn_config):
    """Return {model: (validation_probs, test_probs_or_None)}."""
    out = {}
    classical = _json("classical_tuning_best_params.json") if {"lr", "rf"} & set(models) else {}
    boost = _json("boosting_tuning_best_params.json") if {"xgb", "lgb", "cb"} & set(models) else {}
    balanced = bool(boost.get("balanced", False))

    if {"lr", "rf"} & set(models):
        mat = make_matrices(scheme, add_missing_indicators=True, scale=True, seed=SEED)
        X_tr, y_tr = mat["train"][0], np.asarray(mat["train"][1], dtype=int)
        X_va, X_te = mat["validation"][0], mat["test"][0]
        if "lr" in models:
            cfg = classical.get("logistic_regression", dict(C=0.03, l1_ratio=0.5))
            print(f"Logistic regression (C={cfg['C']}, l1_ratio={cfg['l1_ratio']}) ...")
            model, p, _, _ = fit_lr(X_tr, y_tr, X_va, cfg["C"], cfg["l1_ratio"])
            out["lr"] = (p, model.predict_proba(X_te)[:, 1] if include_test else None)
        if "rf" in models:
            cfg = classical.get("random_forest", dict(min_samples_leaf=10, max_features=0.2, n_estimators=300))
            print(f"Random forest (min_samples_leaf={cfg['min_samples_leaf']}, max_features={cfg['max_features']}) ...")
            model, p, _ = fit_rf(X_tr, y_tr, X_va, cfg["min_samples_leaf"], cfg["max_features"], cfg.get("n_estimators", 300))
            out["rf"] = (p, model.predict_proba(X_te)[:, 1] if include_test else None)

    if {"xgb", "lgb"} & set(models):
        mat = make_matrices(scheme, add_missing_indicators=True, scale=False, seed=SEED)
        X_tr = sanitize_feature_names(mat["train"][0])
        y_tr = np.asarray(mat["train"][1], dtype=int)
        X_va = sanitize_feature_names(mat["validation"][0])
        y_va = np.asarray(mat["validation"][1], dtype=int)
        X_te = sanitize_feature_names(mat["test"][0])
        scale_pos = float((y_tr == 0).sum() / (y_tr == 1).sum()) if balanced else 1.0
        if "xgb" in models:
            c = boost["models"]["xgb"]
            print("XGBoost ...")
            model = _make_xgb_model(c["params"], scale_pos=scale_pos, n_estimators=int(c["best_iteration"]) + 100, seed=SEED)
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
            out["xgb"] = (model.predict_proba(X_va)[:, 1], model.predict_proba(X_te)[:, 1] if include_test else None)
        if "lgb" in models:
            c = boost["models"]["lgb"]
            print("LightGBM ...")
            model = _make_lgb_model(c["params"], balanced=balanced, n_estimators=int(c["best_iteration"]) + 100, seed=SEED)
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], eval_metric="average_precision",
                      callbacks=[lgb.early_stopping(50, verbose=False)])
            out["lgb"] = (model.predict_proba(X_va)[:, 1], model.predict_proba(X_te)[:, 1] if include_test else None)

    if "cb" in models:
        c = boost["models"]["catboost"]
        print("CatBoost (native categoricals) - the slowest model, about 5 minutes ...")
        splits = load_split_data(scheme)
        X_tr, cat_cols = _catboost_frame(splits["train"][0])
        X_va, _ = _catboost_frame(splits["validation"][0])
        y_tr, y_va = np.asarray(splits["train"][1], dtype=int), np.asarray(splits["validation"][1], dtype=int)
        model = _make_catboost_model(c["params"], balanced=balanced, iterations=int(c["best_iteration"]) + 100, seed=SEED)
        model.fit(X_tr, y_tr, cat_features=cat_cols, eval_set=(X_va, y_va), use_best_model=True)
        p_te = None
        if include_test:
            X_te, _ = _catboost_frame(splits["test"][0])
            p_te = model.predict_proba(X_te)[:, 1]
        out["cb"] = (model.predict_proba(X_va)[:, 1], p_te)

    if "nn" in models:
        from src.neural import TUNE_CFGS, build_data, predict, train_one   # imported here so torch is only needed for this model
        cfg = next(c for c in TUNE_CFGS if c["name"] == nn_config)
        print(f"Neural network (config '{nn_config}', seed {SEED}) ...")
        data = build_data(scheme, add_missing_indicators=True)
        model, p, _ = train_one(data, cfg, SEED, None, 40)
        p_te = predict(model, data["test"][0], data["test"][1]) if include_test else None
        out["nn"] = (p, p_te)
    return out


def main():
    parser = argparse.ArgumentParser(description="Save the final models' predicted probabilities.")
    parser.add_argument("--scheme", default="main", choices=["main", "all_years", "random"])
    parser.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS)
    parser.add_argument("--nn-config", default="deep", help="Name of the neural-network config chosen by `src.neural --tune`.")
    parser.add_argument("--include-test", action="store_true",
                        help="Also predict the 2025 test year. Do this once, at the very end.")
    args = parser.parse_args()

    t0 = time.perf_counter()
    meta = _meta(args.scheme)
    preds = predict_models(args.models, args.scheme, args.include_test, args.nn_config)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for idx, name in enumerate(["validation", "test"]):
        if name == "test" and not args.include_test:
            continue
        path = RESULTS_DIR / f"predictions_{name}.csv"
        frame = pd.read_csv(path, index_col="row_id") if path.exists() else None
        if frame is None or len(frame) != len(meta[name]):
            frame = meta[name].copy()
            frame.index.name = "row_id"
        for m, probs in preds.items():
            p = probs[idx]
            if p is None:
                continue
            if len(p) != len(frame):
                raise ValueError(f"{m}: {len(p)} {name} predictions but {len(frame)} rows")
            frame[f"prob_{m}"] = np.asarray(p, dtype=float)
        frame.to_csv(path)
        print(f"Saved {path} ({len(frame):,} rows; models: {[c[5:] for c in frame.columns if c.startswith('prob_')]})")
    print(f"Done in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()