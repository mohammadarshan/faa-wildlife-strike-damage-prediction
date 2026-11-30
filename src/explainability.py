"""Phase 5 explainability: SHAP and validation PR-AUC permutation importance.

Run from the repo root:
    .venv/bin/python -m src.explainability --quick
    .venv/bin/python -m src.explainability

Refits tuned CatBoost (native categoricals) and tuned XGBoost (encoded matrix
with missingness indicators) on TRAIN (2014-2022) using the locked Phase 4
hyperparameters in reports/results/boosting_tuning_best_params.json, and
computes SHAP and permutation importance strictly on VALIDATION (2023-2024).
Test (2025) is never touched here.
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from catboost import Pool
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedShuffleSplit

from src.boosting import _prepare_catboost_native
from src.boosting_tuning import _make_catboost_model, _make_xgb_model
from src.data_loading import ROOT
from src.evaluation import sanitize_feature_names
from src.preprocessing import make_matrices

RESULTS_DIR = ROOT / "reports" / "results"
FIGURES_DIR = ROOT / "reports" / "figures"
BEST_PARAMS_PATH = RESULTS_DIR / "boosting_tuning_best_params.json"
SEED = 42


def load_tuned_params(path: Path = BEST_PARAMS_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run `.venv/bin/python -m src.boosting_tuning` first."
        )
    return json.loads(path.read_text())


def _stratified_sample_indices(y: np.ndarray, sample_size: int, seed: int) -> np.ndarray:
    if sample_size <= 0 or sample_size >= len(y):
        return np.arange(len(y))
    splitter = StratifiedShuffleSplit(n_splits=1, train_size=sample_size, random_state=seed)
    idx, _ = next(splitter.split(np.zeros(len(y)), y))
    return np.sort(idx)


def compute_catboost_shap(
    model,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    cat_cols: list[str],
    sample_size: int = 10000,
    seed: int = SEED,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Compute exact native TreeSHAP values for CatBoost on a validation sample."""
    idx = _stratified_sample_indices(y_val, sample_size, seed)
    X_sub = X_val.iloc[idx]
    y_sub = y_val[idx]
    pool = Pool(X_sub, y_sub, cat_features=cat_cols)
    shap_full = model.get_feature_importance(pool, type="ShapValues")
    shap_vals = shap_full[:, :-1]

    mean_abs = np.abs(shap_vals).mean(axis=0)
    mean_signed = shap_vals.mean(axis=0)
    std_vals = shap_vals.std(axis=0)
    df = pd.DataFrame(
        {
            "feature": list(X_val.columns),
            "mean_abs_shap": mean_abs,
            "mean_shap": mean_signed,
            "std_shap": std_vals,
        }
    ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    return df, shap_vals


def compute_xgb_shap(
    model: xgb.XGBClassifier,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    sample_size: int = 10000,
    seed: int = SEED,
) -> tuple[pd.DataFrame, shap.Explanation]:
    """Compute exact TreeSHAP values via XGBoost pred_contribs on a validation sample."""
    idx = _stratified_sample_indices(y_val, sample_size, seed)
    X_sub = X_val.iloc[idx]
    dmat = xgb.DMatrix(X_sub, feature_names=list(X_sub.columns))
    contribs = model.get_booster().predict(dmat, pred_contribs=True)
    shap_vals = contribs[:, :-1]
    base_vals = contribs[:, -1]

    mean_abs = np.abs(shap_vals).mean(axis=0)
    mean_signed = shap_vals.mean(axis=0)
    std_vals = shap_vals.std(axis=0)
    df = pd.DataFrame(
        {
            "feature": list(X_sub.columns),
            "mean_abs_shap": mean_abs,
            "mean_shap": mean_signed,
            "std_shap": std_vals,
        }
    ).sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))

    explanation = shap.Explanation(
        values=shap_vals,
        base_values=base_vals,
        data=X_sub.to_numpy(dtype=float),
        feature_names=list(X_sub.columns),
    )
    return df, explanation


def compute_permutation_importance_pr_auc(
    model,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    n_repeats: int = 5,
    features: list[str] | None = None,
    seed: int = SEED,
) -> tuple[float, pd.DataFrame]:
    """Compute validation PR-AUC drop when permuting each feature."""
    rng = np.random.default_rng(seed)
    base_prob = model.predict_proba(X_val)[:, 1]
    base_ap = float(average_precision_score(y_val, base_prob))

    feat_list = list(X_val.columns) if features is None else list(features)
    X_work = X_val.copy()
    rows = []
    for col in feat_list:
        orig = X_work[col].to_numpy(copy=True)
        drops = []
        for _ in range(n_repeats):
            perm_idx = rng.permutation(len(orig))
            X_work[col] = orig[perm_idx]
            prob = model.predict_proba(X_work)[:, 1]
            drops.append(base_ap - float(average_precision_score(y_val, prob)))
        X_work[col] = orig
        drops_arr = np.asarray(drops, dtype=float)
        rows.append(
            {
                "feature": col,
                "pr_auc_drop_mean": float(drops_arr.mean()),
                "pr_auc_drop_std": float(drops_arr.std(ddof=1)) if n_repeats > 1 else 0.0,
            }
        )

    df = pd.DataFrame(rows).sort_values("pr_auc_drop_mean", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    return base_ap, df


def plot_catboost_shap_bar(shap_df: pd.DataFrame, path: Path, top_k: int = 20) -> None:
    top = shap_df.head(top_k).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    ax.barh(top["feature"], top["mean_abs_shap"], color="#1f77b4", alpha=0.9)
    ax.set_xlabel("Mean |SHAP value| (impact on log-odds of damage)")
    ax.set_title("CatBoost Native — Global SHAP Feature Importance (Validation 2023–2024)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_xgb_shap_beeswarm(explanation: shap.Explanation, path: Path, max_display: int = 20) -> None:
    plt.figure(figsize=(9.5, 6.8))
    shap.plots.beeswarm(explanation, max_display=max_display, show=False)
    plt.title("XGBoost (Encoded) — SHAP Summary Beeswarm (Validation 2023–2024)", pad=12)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_permutation_importance(
    cb_perm: pd.DataFrame,
    xgb_perm: pd.DataFrame,
    path: Path,
    top_k: int = 18,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.2))

    top_cb = cb_perm.head(top_k).iloc[::-1]
    axes[0].barh(
        top_cb["feature"],
        top_cb["pr_auc_drop_mean"],
        xerr=top_cb["pr_auc_drop_std"],
        color="#2ca02c",
        alpha=0.88,
        capsize=3,
    )
    axes[0].axvline(0.0, color="gray", linestyle="--", linewidth=1.0)
    axes[0].set_xlabel("Validation PR-AUC Drop (mean ± std)")
    axes[0].set_title("CatBoost Native — Permutation Importance")
    axes[0].grid(axis="x", alpha=0.3)

    top_xgb = xgb_perm.head(top_k).iloc[::-1]
    axes[1].barh(
        top_xgb["feature"],
        top_xgb["pr_auc_drop_mean"],
        xerr=top_xgb["pr_auc_drop_std"],
        color="#ff7f0e",
        alpha=0.88,
        capsize=3,
    )
    axes[1].axvline(0.0, color="gray", linestyle="--", linewidth=1.0)
    axes[1].set_xlabel("Validation PR-AUC Drop (mean ± std)")
    axes[1].set_title("XGBoost (Encoded, Top SHAP Features) — Permutation Importance")
    axes[1].grid(axis="x", alpha=0.3)

    fig.suptitle("Validation PR-AUC Permutation Importance (2023–2024)", fontsize=13)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_explainability(
    scheme: str = "main",
    shap_sample: int = 10000,
    perm_repeats: int = 5,
    xgb_perm_top_k: int = 25,
    quick: bool = False,
    seed: int = SEED,
    save: bool = True,
):
    """Run SHAP and permutation importance on tuned CatBoost (native) and XGBoost."""
    cfg = load_tuned_params()
    balanced = bool(cfg.get("balanced", False))
    if quick:
        shap_sample = min(shap_sample, 2000)
        perm_repeats = min(perm_repeats, 2)
        xgb_perm_top_k = min(xgb_perm_top_k, 15)

    # 1. Fit tuned CatBoost native on TRAIN, early-stopped on VALIDATION
    (X_tr_nat, y_tr_nat), (X_va_nat, y_va_nat), cat_cols = _prepare_catboost_native(scheme)
    cb_cfg = cfg["models"]["catboost"]
    cb_iters = int(cb_cfg["best_iteration"]) + 100
    cb_model = _make_catboost_model(cb_cfg["params"], balanced=balanced, iterations=cb_iters, seed=seed)
    t0 = time.perf_counter()
    cb_model.fit(X_tr_nat, y_tr_nat, cat_features=cat_cols, eval_set=(X_va_nat, y_va_nat), use_best_model=True)
    cb_fit_s = time.perf_counter() - t0

    cb_shap_df, _ = compute_catboost_shap(
        cb_model, X_va_nat, y_va_nat, cat_cols=cat_cols, sample_size=shap_sample, seed=seed
    )
    cb_base_ap, cb_perm_df = compute_permutation_importance_pr_auc(
        cb_model, X_va_nat, y_va_nat, n_repeats=perm_repeats, seed=seed
    )

    # 2. Fit tuned XGBoost (encoded with missing indicators) on TRAIN, early-stopped on VALIDATION
    mat_mi = make_matrices(scheme, add_missing_indicators=True, scale=False, seed=seed)
    X_tr = sanitize_feature_names(mat_mi["train"][0])
    y_tr = np.asarray(mat_mi["train"][1], dtype=int)
    X_va = sanitize_feature_names(mat_mi["validation"][0])
    y_va = np.asarray(mat_mi["validation"][1], dtype=int)

    xgb_cfg = cfg["models"]["xgb"]
    scale_pos = float((y_tr == 0).sum() / (y_tr == 1).sum()) if balanced else 1.0
    xgb_iters = int(xgb_cfg["best_iteration"]) + 100
    xgb_model = _make_xgb_model(xgb_cfg["params"], scale_pos=scale_pos, n_estimators=xgb_iters, seed=seed)
    t0 = time.perf_counter()
    xgb_model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    xgb_fit_s = time.perf_counter() - t0

    xgb_shap_df, xgb_expl = compute_xgb_shap(
        xgb_model, X_va, y_va, sample_size=shap_sample, seed=seed
    )
    top_xgb_feats = xgb_shap_df["feature"].head(xgb_perm_top_k).tolist()
    xgb_base_ap, xgb_perm_df = compute_permutation_importance_pr_auc(
        xgb_model, X_va, y_va, n_repeats=perm_repeats, features=top_xgb_feats, seed=seed
    )

    summary = {
        "scheme": scheme,
        "shap_sample_size": int(min(shap_sample, len(y_va))),
        "perm_repeats": int(perm_repeats),
        "catboost_native": {
            "val_pr_auc": cb_base_ap,
            "fit_seconds": round(cb_fit_s, 2),
            "top_15_shap": cb_shap_df.head(15).to_dict(orient="records"),
            "top_15_permutation": cb_perm_df.head(15).to_dict(orient="records"),
        },
        "xgb_encoded": {
            "val_pr_auc": xgb_base_ap,
            "fit_seconds": round(xgb_fit_s, 2),
            "top_15_shap": xgb_shap_df.head(15).to_dict(orient="records"),
            "top_15_permutation": xgb_perm_df.head(15).to_dict(orient="records"),
        },
    }

    if save:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        cb_shap_df.to_csv(RESULTS_DIR / "shap_catboost_val.csv", index=False)
        xgb_shap_df.to_csv(RESULTS_DIR / "shap_xgb_val.csv", index=False)
        cb_perm_df.to_csv(RESULTS_DIR / "perm_importance_catboost_val.csv", index=False)
        xgb_perm_df.to_csv(RESULTS_DIR / "perm_importance_xgb_val.csv", index=False)
        (RESULTS_DIR / "explainability_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

        plot_catboost_shap_bar(cb_shap_df, FIGURES_DIR / "val_shap_catboost_bar.png")
        plot_xgb_shap_beeswarm(xgb_expl, FIGURES_DIR / "val_shap_xgb_beeswarm.png")
        plot_permutation_importance(cb_perm_df, xgb_perm_df, FIGURES_DIR / "val_permutation_importance.png")

    return cb_shap_df, cb_perm_df, xgb_shap_df, xgb_perm_df, summary


def main():
    parser = argparse.ArgumentParser(description="Phase 5 SHAP and permutation importance on validation.")
    parser.add_argument("--scheme", default="main", choices=["main", "all_years", "random"])
    parser.add_argument("--shap-sample", type=int, default=10000, help="Stratified validation sample for SHAP.")
    parser.add_argument("--perm-repeats", type=int, default=5, help="Repeats per feature for permutation importance.")
    parser.add_argument("--quick", action="store_true", help="Fast smoke-test settings.")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    cb_shap, cb_perm, xgb_shap, xgb_perm, summary = run_explainability(
        scheme=args.scheme,
        shap_sample=args.shap_sample,
        perm_repeats=args.perm_repeats,
        quick=args.quick,
        seed=args.seed,
        save=True,
    )

    print(f"=== CatBoost Native (Val PR-AUC = {summary['catboost_native']['val_pr_auc']:.4f}) ===")
    print("\nTop 15 Global SHAP Features:")
    print(cb_shap.head(15).round(4).to_string(index=False))
    print("\nTop 15 Permutation Importance Features (Val PR-AUC Drop):")
    print(cb_perm.head(15).round(5).to_string(index=False))

    print(f"\n=== XGBoost Encoded (Val PR-AUC = {summary['xgb_encoded']['val_pr_auc']:.4f}) ===")
    print("\nTop 15 Global SHAP Features:")
    print(xgb_shap.head(15).round(4).to_string(index=False))
    print("\nTop 15 Permutation Importance Features (Val PR-AUC Drop):")
    print(xgb_perm.head(15).round(5).to_string(index=False))

    print(f"\nSaved explainability outputs to {RESULTS_DIR} and figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
