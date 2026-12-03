"""Professor checkpoint-feedback diagnostics & ablations (strictly 2014-2024; 2025 untouched).

Run from the repo root:
    .venv/bin/python -m src.professor_feedback
    .venv/bin/python -m src.professor_feedback --quick

Addresses every methodological point raised in the CS 6140 checkpoint evaluation:
1. Pre-impact feature restriction vs. full feature set (dropping SPECIES, SIZE, species_unknown)
2. Reporting completeness vs. true physical damage risk:
   - Completeness-only baseline (zero feature values, missingness indicators only)
   - Complete missingness ablation across XGBoost, LightGBM, CatBoost encoded, and CatBoost native
   - Matched-completeness slice evaluation (complete vs. partial vs. sparse flight records)
3. Duplicate-record audit & deduplicated-train sensitivity check (exact and near-duplicates)
4. Consistent expanding-window temporal validation across model families (2021-2024)
   with strictly internal early stopping (no peeking at the evaluated year)
5. Frequency-encoding collision audit on train (2014-2022): concrete pairs with near-equal
   frequencies but sharply different damage rates
"""
import argparse
import json
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.boosting import _prepare_catboost_native, fit_catboost, fit_lightgbm, fit_xgboost
from src.boosting_tuning import _make_catboost_model, _make_lgb_model, _make_xgb_model
from src.classical import _sklearn_version
from src.cost_thresholds import expected_cost_curve
from src.data_loading import KEEP, ROOT, load_raw, make_target, split_features
from src.evaluation import evaluate_predictions, sanitize_feature_names
from src.preprocessing import (
    BINARY,
    HIGH_CARD,
    LOW_CARD,
    NUMERIC,
    FrequencyEncoder,
    _to_object,
    add_features,
    make_matrices,
)
from src.splits import YEAR_SCHEMES, load_split_data

RESULTS_DIR = ROOT / "reports" / "results"
FIGURES_DIR = ROOT / "reports" / "figures"
SEED = 42

# Features reliably known only after impact (post-strike wildlife identification)
POST_IMPACT_COLS = {"SPECIES", "SIZE", "species_unknown"}
FLIGHT_COMPLETENESS_COLS = ["HEIGHT", "SPEED", "SKY", "PHASE_OF_FLIGHT", "AC_MASS"]
NEAR_DUP_KEYS = ["INCIDENT_DATE", "TIME", "AIRPORT_ID", "OPID", "AIRCRAFT", "PHASE_OF_FLIGHT", "SPECIES"]


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _build_subset_preprocessor(
    num_cols: list[str],
    low_card: list[str],
    high_card: list[str],
    bin_cols: list[str],
    add_missing_indicators: bool = True,
    scale: bool = False,
) -> ColumnTransformer:
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=add_missing_indicators))]
    if scale:
        num_steps.append(("scale", StandardScaler()))

    cat_imputer = (
        SimpleImputer(strategy="constant", fill_value="(blank)")
        if add_missing_indicators
        else SimpleImputer(strategy="most_frequent")
    )
    cat_steps = [
        ("to_object", FunctionTransformer(_to_object, feature_names_out="one-to-one")),
        ("impute", cat_imputer),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=200,
                                 sparse_output=False, dtype=np.float32)),
    ]
    freq_steps = [("freq", FrequencyEncoder(blank="keep" if add_missing_indicators else "mode"))]
    if scale:
        freq_steps.append(("scale", StandardScaler()))

    transformers = [
        ("num", Pipeline(num_steps), num_cols),
        ("cat", Pipeline(cat_steps), low_card),
        ("freq", Pipeline(freq_steps), high_card),
    ]
    if bin_cols:
        transformers.append(("bin", "passthrough", bin_cols))

    pre = ColumnTransformer(transformers, verbose_feature_names_out=False)
    pre.set_output(transform="pandas")
    return pre


def _prep_catboost_df(
    X_tr_raw: pd.DataFrame,
    X_ev_raw: pd.DataFrame,
    feature_cols: list[str],
    cat_cols: list[str],
    mode_impute: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    X_tr = add_features(X_tr_raw)[feature_cols].copy()
    X_ev = add_features(X_ev_raw)[feature_cols].copy()
    num_cols = [c for c in feature_cols if c in NUMERIC]

    if mode_impute:
        for c in num_cols:
            med = float(pd.to_numeric(X_tr[c], errors="coerce").median())
            med = med if not np.isnan(med) else 0.0
            X_tr[c] = pd.to_numeric(X_tr[c], errors="coerce").fillna(med)
            X_ev[c] = pd.to_numeric(X_ev[c], errors="coerce").fillna(med)
        for c in cat_cols:
            counts = X_tr[c].dropna().astype(str).value_counts()
            mode = str(counts.index[0]) if len(counts) else "(blank)"
            X_tr[c] = X_tr[c].astype(object).where(X_tr[c].notna(), mode).astype(str)
            X_ev[c] = X_ev[c].astype(object).where(X_ev[c].notna(), mode).astype(str)
    else:
        for c in cat_cols:
            X_tr[c] = X_tr[c].astype(object).where(X_tr[c].notna(), "(blank)").astype(str)
            X_ev[c] = X_ev[c].astype(object).where(X_ev[c].notna(), "(blank)").astype(str)
    return X_tr, X_ev


def _best_cost_savings(y_true: np.ndarray, y_prob: np.ndarray, ratio: int) -> float:
    grid = np.linspace(0.005, 0.95, 400)
    costs = expected_cost_curve(y_true, y_prob, fn_fp_ratio=ratio, thresholds=grid)
    never_cost = float(ratio * np.mean(y_true))
    return float(100.0 * (never_cost - costs.min()) / never_cost)


def _fit_lr(X_tr, y_tr, X_va, C: float, l1_ratio: float, max_iter: int = 200):
    kwargs = dict(solver="saga", C=C, l1_ratio=l1_ratio, max_iter=max_iter, tol=1e-3, random_state=SEED)
    if _sklearn_version() < (1, 8):
        kwargs["penalty"] = "elasticnet"
    model = LogisticRegression(**kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(X_tr, y_tr)
    return model, model.predict_proba(X_va)[:, 1]


def _fit_rf(X_tr, y_tr, X_va, min_leaf: int, max_features, n_estimators: int):
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        min_samples_leaf=min_leaf,
        max_features=max_features,
        n_jobs=-1,
        random_state=SEED,
    )
    model.fit(X_tr, y_tr)
    return model, model.predict_proba(X_va)[:, 1]


# =============================================================================
# 1. Pre-impact restricted features vs. full feature set
# =============================================================================
def run_preimpact_comparison(boost_cfg: dict, cls_cfg: dict, quick: bool = False):
    """Compare Full (31 features) vs. Pre-impact (28 features, no SPECIES/SIZE/species_unknown)."""
    splits = load_split_data("main")
    X_tr_raw, y_tr = splits["train"]
    X_va_raw, y_va = splits["validation"]
    y_tr = np.asarray(y_tr, dtype=int)
    y_va = np.asarray(y_va, dtype=int)

    rows = []
    cb_probs_by_set = {}

    for feat_set_name, drop_post in [("Full (31 features)", False), ("Pre-impact only (no SPECIES/SIZE)", True)]:
        low_c = [c for c in LOW_CARD if not (drop_post and c in POST_IMPACT_COLS)]
        high_c = [c for c in HIGH_CARD if not (drop_post and c in POST_IMPACT_COLS)]
        bin_c = [c for c in BINARY if not (drop_post and c in POST_IMPACT_COLS)]
        cat_cols = low_c + high_c
        feat_cols = NUMERIC + cat_cols + bin_c

        # Encoded matrices (tree unscaled + classical scaled)
        X_tr_feat = add_features(X_tr_raw)
        X_va_feat = add_features(X_va_raw)
        pre_tree = _build_subset_preprocessor(NUMERIC, low_c, high_c, bin_c, add_missing_indicators=True, scale=False)
        X_tr_enc = sanitize_feature_names(pre_tree.fit_transform(X_tr_feat))
        X_va_enc = sanitize_feature_names(pre_tree.transform(X_va_feat))

        # XGBoost (tuned)
        xgb_c = boost_cfg["models"]["xgb"]
        n_xgb = 250 if quick else int(xgb_c["best_iteration"]) + 100
        m_xgb = _make_xgb_model(xgb_c["params"], scale_pos=1.0, n_estimators=n_xgb, seed=SEED)
        m_xgb.fit(X_tr_enc, y_tr, eval_set=[(X_va_enc, y_va)], verbose=False)
        p_xgb = m_xgb.predict_proba(X_va_enc)[:, 1]
        r_xgb = evaluate_predictions(y_va, p_xgb, "XGBoost (tuned)")
        r_xgb.update(feature_set=feat_set_name, savings_5to1=_best_cost_savings(y_va, p_xgb, 5), savings_10to1=_best_cost_savings(y_va, p_xgb, 10))
        rows.append(r_xgb)

        # LightGBM (tuned)
        lgb_c = boost_cfg["models"]["lgb"]
        n_lgb = 250 if quick else int(lgb_c["best_iteration"]) + 100
        m_lgb = _make_lgb_model(lgb_c["params"], balanced=False, n_estimators=n_lgb, seed=SEED)
        m_lgb.fit(X_tr_enc, y_tr, eval_set=[(X_va_enc, y_va)], eval_metric="average_precision",
                  callbacks=[lgb.early_stopping(50, verbose=False)])
        p_lgb = m_lgb.predict_proba(X_va_enc)[:, 1]
        r_lgb = evaluate_predictions(y_va, p_lgb, "LightGBM (tuned)")
        r_lgb.update(feature_set=feat_set_name, savings_5to1=_best_cost_savings(y_va, p_lgb, 5), savings_10to1=_best_cost_savings(y_va, p_lgb, 10))
        rows.append(r_lgb)

        # CatBoost native (tuned) — use Logloss for early stopping to avoid CatBoost PRAUC iter-0 tie bug
        X_tr_cb, X_va_cb = _prep_catboost_df(X_tr_raw, X_va_raw, feat_cols, cat_cols, mode_impute=False)
        cb_c = boost_cfg["models"]["catboost"]
        n_cb = 250 if quick else 1500
        m_cb = CatBoostClassifier(
            iterations=n_cb,
            eval_metric="Logloss",
            early_stopping_rounds=50,
            random_seed=SEED,
            allow_writing_files=False,
            verbose=False,
            thread_count=-1,
            **cb_c["params"],
        )
        m_cb.fit(X_tr_cb, y_tr, cat_features=cat_cols, eval_set=(X_va_cb, y_va), use_best_model=True)
        p_cb = m_cb.predict_proba(X_va_cb)[:, 1]
        cb_probs_by_set[feat_set_name] = p_cb
        r_cb = evaluate_predictions(y_va, p_cb, "CatBoost native (tuned)")
        r_cb.update(feature_set=feat_set_name, savings_5to1=_best_cost_savings(y_va, p_cb, 5), savings_10to1=_best_cost_savings(y_va, p_cb, 10))
        rows.append(r_cb)

        # Classical tuned (scaled)
        pre_cls = _build_subset_preprocessor(NUMERIC, low_c, high_c, bin_c, add_missing_indicators=True, scale=True)
        X_tr_s = pre_cls.fit_transform(X_tr_feat)
        X_va_s = pre_cls.transform(X_va_feat)

        rf_c = cls_cfg["random_forest"]
        n_rf = 100 if quick else int(rf_c["n_estimators"])
        _, p_rf = _fit_rf(X_tr_s, y_tr, X_va_s, int(rf_c["min_samples_leaf"]), rf_c["max_features"], n_rf)
        r_rf = evaluate_predictions(y_va, p_rf, "Random Forest (tuned)")
        r_rf.update(feature_set=feat_set_name, savings_5to1=_best_cost_savings(y_va, p_rf, 5), savings_10to1=_best_cost_savings(y_va, p_rf, 10))
        rows.append(r_rf)

        lr_c = cls_cfg["logistic_regression"]
        _, p_lr = _fit_lr(X_tr_s, y_tr, X_va_s, float(lr_c["C"]), float(lr_c["l1_ratio"]), max_iter=30 if quick else 200)
        r_lr = evaluate_predictions(y_va, p_lr, "Logistic Regression (tuned)")
        r_lr.update(feature_set=feat_set_name, savings_5to1=_best_cost_savings(y_va, p_lr, 5), savings_10to1=_best_cost_savings(y_va, p_lr, 10))
        rows.append(r_lr)

    df = pd.DataFrame(rows)
    return df, cb_probs_by_set, X_va_raw, y_va


def plot_preimpact_vs_full(df: pd.DataFrame, path: Path) -> None:
    models = ["CatBoost native (tuned)", "XGBoost (tuned)", "LightGBM (tuned)", "Random Forest (tuned)", "Logistic Regression (tuned)"]
    full = df[df["feature_set"].str.startswith("Full")].set_index("model").loc[models]
    pre = df[df["feature_set"].str.startswith("Pre-impact")].set_index("model").loc[models]

    x = np.arange(len(models))
    w = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))

    axes[0].bar(x - w / 2, full["pr_auc"], w, label="Full (31 features)", color="#1f77b4")
    axes[0].bar(x + w / 2, pre["pr_auc"], w, label="Pre-impact only (no SPECIES/SIZE)", color="#ff7f0e")
    for i in range(len(models)):
        axes[0].text(x[i] - w / 2, full["pr_auc"].iloc[i] + 0.006, f"{full['pr_auc'].iloc[i]:.3f}", ha="center", fontsize=8)
        axes[0].text(x[i] + w / 2, pre["pr_auc"].iloc[i] + 0.006, f"{pre['pr_auc'].iloc[i]:.3f}", ha="center", fontsize=8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([m.replace(" (tuned)", "") for m in models], rotation=18, ha="right")
    axes[0].set_ylabel("Validation PR-AUC (base rate = 0.037)")
    axes[0].set_title("Validation PR-AUC: Full vs. Pre-Impact Restricted")
    axes[0].set_ylim(0, 0.48)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend()

    axes[1].bar(x - w / 2, full["savings_5to1"], w, label="Full (31 features)", color="#1f77b4")
    axes[1].bar(x + w / 2, pre["savings_5to1"], w, label="Pre-impact only (no SPECIES/SIZE)", color="#ff7f0e")
    for i in range(len(models)):
        axes[1].text(x[i] - w / 2, full["savings_5to1"].iloc[i] + 0.6, f"{full['savings_5to1'].iloc[i]:.1f}%", ha="center", fontsize=8)
        axes[1].text(x[i] + w / 2, pre["savings_5to1"].iloc[i] + 0.6, f"{pre['savings_5to1'].iloc[i]:.1f}%", ha="center", fontsize=8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([m.replace(" (tuned)", "") for m in models], rotation=18, ha="right")
    axes[1].set_ylabel("Cost Savings vs. Never-Alert at 5:1 (%)")
    axes[1].set_title("Operational Cost Savings (5:1 FN:FP): Full vs. Pre-Impact")
    axes[1].set_ylim(0, 44)
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend()

    fig.suptitle("Impact of Removing Post-Impact Wildlife Identification (SPECIES, SIZE)", fontsize=13)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# =============================================================================
# 2. Reporting completeness vs. true damage risk + complete missingness ablation
# =============================================================================
def _build_completeness_matrix(X_raw: pd.DataFrame, blank_cols: list[str]) -> pd.DataFrame:
    """Features containing ONLY missingness flags and completeness counts (zero actual values)."""
    out = {}
    for c in blank_cols:
        out[f"isna_{c}"] = X_raw[c].isna().astype(np.float32).to_numpy()
    mat = pd.DataFrame(out, index=X_raw.index)
    mat["n_missing"] = mat.sum(axis=1)
    mat["pct_missing"] = mat["n_missing"] / max(1, len(blank_cols))
    return mat


def run_completeness_and_ablation(
    cb_probs_by_set: dict[str, np.ndarray],
    X_va_raw: pd.DataFrame,
    y_va: np.ndarray,
    quick: bool = False,
):
    """Test completeness-only baseline, full missingness ablation (incl. CatBoost), and matched-completeness slices."""
    splits = load_split_data("main")
    X_tr_raw, y_tr = splits["train"]
    y_tr = np.asarray(y_tr, dtype=int)

    # 2a. Completeness-only models (zero actual feature values!)
    blank_cols = [c for c in KEEP if X_tr_raw[c].isna().any()]
    X_tr_comp = _build_completeness_matrix(X_tr_raw, blank_cols)
    X_va_comp = _build_completeness_matrix(X_va_raw, blank_cols)

    _, p_comp_lgb, t_clgb = fit_lightgbm(X_tr_comp, y_tr, X_va_comp, y_va, balanced=False)
    scaler = StandardScaler()
    _, p_comp_lr = _fit_lr(scaler.fit_transform(X_tr_comp), y_tr, scaler.transform(X_va_comp), C=0.1, l1_ratio=0.5)

    comp_models_df = pd.DataFrame([
        evaluate_predictions(y_va, p_comp_lgb, "Completeness-Only (LightGBM, no feature values)", train_seconds=t_clgb),
        evaluate_predictions(y_va, p_comp_lr, "Completeness-Only (LogReg, no feature values)"),
    ])

    # 2b. Complete missingness ablation across ALL boosting models (incl. CatBoost encoded & native)
    ablation_rows = []
    for add_mi, tag in [(True, "with missing ind."), (False, "no missing ind.")]:
        mat = make_matrices("main", add_missing_indicators=add_mi, scale=False, seed=SEED)
        X_tr_e = sanitize_feature_names(mat["train"][0])
        X_va_e = sanitize_feature_names(mat["validation"][0])
        _, p_x, t_x = fit_xgboost(X_tr_e, y_tr, X_va_e, y_va)
        ablation_rows.append(evaluate_predictions(y_va, p_x, f"XGBoost ({tag})", train_seconds=t_x))
        _, p_l, t_l = fit_lightgbm(X_tr_e, y_tr, X_va_e, y_va)
        ablation_rows.append(evaluate_predictions(y_va, p_l, f"LightGBM ({tag})", train_seconds=t_l))

        cb_iters = 300 if quick else 1500
        cb_e = CatBoostClassifier(
            iterations=cb_iters, learning_rate=0.05, depth=6, eval_metric="Logloss",
            early_stopping_rounds=50, random_seed=SEED, allow_writing_files=False, verbose=False, thread_count=-1
        )
        cb_e.fit(X_tr_e, y_tr, eval_set=(X_va_e, y_va), use_best_model=True)
        ablation_rows.append(evaluate_predictions(y_va, cb_e.predict_proba(X_va_e)[:, 1], f"CatBoost encoded ({tag})"))

        (X_tr_n, _), (X_va_n, _), cat_cols = _prepare_catboost_native("main", mode_impute=(not add_mi))
        cb_n = CatBoostClassifier(
            iterations=cb_iters, learning_rate=0.05, depth=6, eval_metric="Logloss",
            early_stopping_rounds=50, random_seed=SEED, allow_writing_files=False, verbose=False, thread_count=-1
        )
        cb_n.fit(X_tr_n, y_tr, cat_features=cat_cols, eval_set=(X_va_n, y_va), use_best_model=True)
        ablation_rows.append(evaluate_predictions(y_va, cb_n.predict_proba(X_va_n)[:, 1], f"CatBoost native ({tag})"))

    ablation_df = pd.DataFrame(ablation_rows)

    # 2c. Matched-completeness slice analysis on validation
    n_blank_5 = X_va_raw[FLIGHT_COMPLETENESS_COLS].isna().sum(axis=1).to_numpy()
    strata = [
        ("Complete (0 of 5 key fields blank)", n_blank_5 == 0),
        ("Partial (1–2 of 5 blank)", (n_blank_5 >= 1) & (n_blank_5 <= 2)),
        ("Sparse (3–5 of 5 blank)", n_blank_5 >= 3),
    ]
    slice_rows = []
    p_full = cb_probs_by_set["Full (31 features)"]
    p_pre = cb_probs_by_set["Pre-impact only (no SPECIES/SIZE)"]
    for label, mask in strata:
        ys = y_va[mask]
        rate = float(ys.mean())
        for mname, probs in [
            ("CatBoost native (Full)", p_full[mask]),
            ("CatBoost native (Pre-impact)", p_pre[mask]),
            ("Completeness-Only (LightGBM)", p_comp_lgb[mask]),
        ]:
            ap = float(average_precision_score(ys, probs))
            roc = float(roc_auc_score(ys, probs))
            slice_rows.append({
                "completeness_stratum": label,
                "n": int(mask.sum()),
                "damaged": int(ys.sum()),
                "damage_rate": rate,
                "model": mname,
                "pr_auc": ap,
                "lift": ap / rate if rate > 0 else 0.0,
                "roc_auc": roc,
            })
    slices_df = pd.DataFrame(slice_rows)
    return comp_models_df, ablation_df, slices_df


def plot_completeness_vs_risk(slices_df: pd.DataFrame, comp_models_df: pd.DataFrame, path: Path) -> None:
    strata = ["Complete (0 of 5 key fields blank)", "Partial (1–2 of 5 blank)", "Sparse (3–5 of 5 blank)"]
    short = ["Complete\n(0/5 blank)", "Partial\n(1–2/5 blank)", "Sparse\n(3–5/5 blank)"]
    models = ["CatBoost native (Full)", "CatBoost native (Pre-impact)", "Completeness-Only (LightGBM)"]
    colors = ["#1f77b4", "#ff7f0e", "#7f7f7f"]

    x = np.arange(len(strata))
    w = 0.25
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))

    for idx, (m, c) in enumerate(zip(models, colors)):
        sub = slices_df[slices_df["model"] == m].set_index("completeness_stratum").loc[strata]
        axes[0].bar(x + (idx - 1) * w, sub["lift"], w, label=m, color=c)
        axes[1].bar(x + (idx - 1) * w, sub["roc_auc"], w, label=m, color=c)
        for i in range(len(strata)):
            axes[0].text(x[i] + (idx - 1) * w, sub["lift"].iloc[i] + 0.25, f"{sub['lift'].iloc[i]:.1f}x", ha="center", fontsize=8)
            axes[1].text(x[i] + (idx - 1) * w, sub["roc_auc"].iloc[i] + 0.012, f"{sub['roc_auc'].iloc[i]:.2f}", ha="center", fontsize=8)

    axes[0].axhline(1.0, color="red", linestyle="--", linewidth=1.0, label="No-skill (1.0x)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(short)
    axes[0].set_ylabel("PR-AUC Lift (PR-AUC / Stratum Damage Rate)")
    axes[0].set_title("Within-Stratum Lift (Controls for Reporting Completeness)")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].axhline(0.5, color="red", linestyle="--", linewidth=1.0, label="No-skill (0.50)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short)
    axes[1].set_ylabel("ROC-AUC")
    axes[1].set_ylim(0.45, 0.96)
    axes[1].set_title("Within-Stratum ROC-AUC (Completeness Held Constant)")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8)

    comp_ap = comp_models_df.iloc[0]["pr_auc"]
    fig.suptitle(
        f"Damage Risk vs. Reporting Completeness (Overall Completeness-Only PR-AUC = {comp_ap:.4f} vs. Full CatBoost 0.419)",
        fontsize=12.5,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# =============================================================================
# 3. Duplicate-record audit & deduplicated-train sensitivity check
# =============================================================================
def run_duplicate_audit(boost_cfg: dict, quick: bool = False) -> dict:
    """Quantify exact/near-duplicates in 2014-2024 and verify impact on validation PR-AUC."""
    df = load_raw()
    df["target"] = make_target(df)
    yr = pd.to_numeric(df["INCIDENT_YEAR"], errors="coerce")
    tr_lo, tr_hi = YEAR_SCHEMES["main"]["train"]
    va_lo, va_hi = YEAR_SCHEMES["main"]["validation"]
    dev = df[yr.between(tr_lo, va_hi)].copy()
    split_arr = np.where(yr.loc[dev.index] <= tr_hi, "train", "validation")

    exact_cols = ["INCIDENT_DATE"] + KEEP + ["target"]
    exact_dup_mask = dev.duplicated(subset=exact_cols, keep=False)
    exact_extra_mask = dev.duplicated(subset=exact_cols, keep="first")

    near_dup_mask = dev.duplicated(subset=NEAR_DUP_KEYS, keep=False)
    near_extra_mask = dev.duplicated(subset=NEAR_DUP_KEYS, keep="first")

    # Cross-split near-duplicates (key appearing in both train and validation)
    keys = list(zip(*(dev[c].astype(object).fillna("<NA>").astype(str) for c in NEAR_DUP_KEYS)))
    tr_keys = {k for k, sp in zip(keys, split_arr) if sp == "train"}
    va_keys = {k for k, sp in zip(keys, split_arr) if sp == "validation"}
    cross_split_keys = len(tr_keys & va_keys)

    # Sensitivity refit: tuned CatBoost native on full train vs. deduplicated train
    X_all, y_all, _ = split_features(dev)
    tr_mask = split_arr == "train"
    va_mask = split_arr == "validation"
    tr_keep_dedup = tr_mask & (~near_extra_mask.to_numpy())
    va_keep_dedup = va_mask & (~near_extra_mask.to_numpy())

    X_tr_full, y_tr_full = X_all.iloc[tr_mask], np.asarray(y_all.iloc[tr_mask], dtype=int)
    X_tr_dedup, y_tr_dedup = X_all.iloc[tr_keep_dedup], np.asarray(y_all.iloc[tr_keep_dedup], dtype=int)
    X_va_full, y_va_full = X_all.iloc[va_mask], np.asarray(y_all.iloc[va_mask], dtype=int)
    X_va_dedup, y_va_dedup = X_all.iloc[va_keep_dedup], np.asarray(y_all.iloc[va_keep_dedup], dtype=int)

    cat_cols = LOW_CARD + HIGH_CARD
    feat_cols = NUMERIC + cat_cols + BINARY
    cb_c = boost_cfg["models"]["catboost"]
    n_cb = 250 if quick else int(cb_c["best_iteration"]) + 100

    sens_rows = []
    for train_label, Xtr, ytr in [("Full train", X_tr_full, y_tr_full), ("Deduplicated train (near-dup dropped)", X_tr_dedup, y_tr_dedup)]:
        Xtr_cb, Xva_cb_full = _prep_catboost_df(Xtr, X_va_full, feat_cols, cat_cols)
        _, Xva_cb_dedup = _prep_catboost_df(Xtr, X_va_dedup, feat_cols, cat_cols)
        m_cb = CatBoostClassifier(
            iterations=n_cb,
            eval_metric="Logloss",
            early_stopping_rounds=50,
            random_seed=SEED,
            allow_writing_files=False,
            verbose=False,
            thread_count=-1,
            **cb_c["params"],
        )
        m_cb.fit(Xtr_cb, ytr, cat_features=cat_cols, eval_set=(Xva_cb_full, y_va_full), use_best_model=True)
        for val_label, Xv, yv in [("Full val", Xva_cb_full, y_va_full), ("Deduplicated val", Xva_cb_dedup, y_va_dedup)]:
            r = evaluate_predictions(yv, m_cb.predict_proba(Xv)[:, 1], f"CatBoost native | {train_label} -> {val_label}")
            sens_rows.append(r)

    return {
        "dev_rows_2014_2024": int(len(dev)),
        "exact_dup_extra_rows": int(exact_extra_mask.sum()),
        "exact_dup_extra_pct": float(exact_extra_mask.mean() * 100.0),
        "exact_dup_damage_rate": float(dev.loc[exact_dup_mask, "target"].mean()) if exact_dup_mask.any() else 0.0,
        "exact_unique_damage_rate": float(dev.loc[~exact_dup_mask, "target"].mean()),
        "near_dup_extra_rows": int(near_extra_mask.sum()),
        "near_dup_extra_pct": float(near_extra_mask.mean() * 100.0),
        "near_dup_damage_rate": float(dev.loc[near_dup_mask, "target"].mean()) if near_dup_mask.any() else 0.0,
        "near_unique_damage_rate": float(dev.loc[~near_dup_mask, "target"].mean()),
        "cross_split_near_dup_keys": int(cross_split_keys),
        "train_rows_removed_near_dup": int(tr_mask.sum() - tr_keep_dedup.sum()),
        "val_rows_removed_near_dup": int(va_mask.sum() - va_keep_dedup.sum()),
        "sensitivity_refits": sens_rows,
    }


# =============================================================================
# 4. Consistent expanding-window temporal validation (2021-2024)
# =============================================================================
def run_temporal_cv(boost_cfg: dict, cls_cfg: dict, quick: bool = False) -> pd.DataFrame:
    """Expanding-window temporal CV (eval years 2021, 2022, 2023, 2024) with zero eval-year early-stopping peek."""
    df = load_raw()
    df["target"] = make_target(df)
    yr = pd.to_numeric(df["INCIDENT_YEAR"], errors="coerce")
    X_all, y_all, _ = split_features(df)
    y_all = np.asarray(y_all, dtype=int)

    eval_years = [2023, 2024] if quick else [2021, 2022, 2023, 2024]
    cat_cols = LOW_CARD + HIGH_CARD
    feat_cols = NUMERIC + cat_cols + BINARY
    rows = []

    for eval_yr in eval_years:
        tr_inner_mask = yr.between(2014, eval_yr - 2).to_numpy()
        es_mask = (yr == (eval_yr - 1)).to_numpy()
        tr_full_mask = yr.between(2014, eval_yr - 1).to_numpy()
        ev_mask = (yr == eval_yr).to_numpy()

        X_tr_in_raw, y_tr_in = X_all.iloc[tr_inner_mask], y_all[tr_inner_mask]
        X_es_raw, y_es = X_all.iloc[es_mask], y_all[es_mask]
        X_tr_full_raw, y_tr_full = X_all.iloc[tr_full_mask], y_all[tr_full_mask]
        X_ev_raw, y_ev = X_all.iloc[ev_mask], y_all[ev_mask]

        # Preprocessors fitted strictly on the respective training windows
        pre_in = _build_subset_preprocessor(NUMERIC, LOW_CARD, HIGH_CARD, BINARY, True, False)
        X_tr_in_enc = sanitize_feature_names(pre_in.fit_transform(add_features(X_tr_in_raw)))
        X_es_enc = sanitize_feature_names(pre_in.transform(add_features(X_es_raw)))

        pre_full = _build_subset_preprocessor(NUMERIC, LOW_CARD, HIGH_CARD, BINARY, True, False)
        X_tr_full_enc = sanitize_feature_names(pre_full.fit_transform(add_features(X_tr_full_raw)))
        X_ev_enc = sanitize_feature_names(pre_full.transform(add_features(X_ev_raw)))

        # XGBoost: pick best_iter on internal year (eval_yr - 1), refit on 2014..(eval_yr - 1), score on untouched eval_yr
        xgb_p = boost_cfg["models"]["xgb"]["params"]
        max_trees = 250 if quick else 1500
        m_xgb_es = _make_xgb_model(xgb_p, scale_pos=1.0, n_estimators=max_trees, seed=SEED)
        m_xgb_es.fit(X_tr_in_enc, y_tr_in, eval_set=[(X_es_enc, y_es)], verbose=False)
        best_it_xgb = max(50, int(m_xgb_es.best_iteration) + 1)
        m_xgb_refit = xgb.XGBClassifier(
            n_estimators=best_it_xgb, tree_method="hist", eval_metric="aucpr", random_state=SEED, n_jobs=-1, **xgb_p
        )
        m_xgb_refit.fit(X_tr_full_enc, y_tr_full, verbose=False)
        r = evaluate_predictions(y_ev, m_xgb_refit.predict_proba(X_ev_enc)[:, 1], "XGBoost (tuned)")
        r.update(eval_year=eval_yr, base_rate=float(y_ev.mean()), selected_iter=best_it_xgb)
        rows.append(r)

        # LightGBM: internal early stop on (eval_yr - 1), refit on 2014..(eval_yr - 1)
        lgb_p = boost_cfg["models"]["lgb"]["params"]
        m_lgb_es = _make_lgb_model(lgb_p, balanced=False, n_estimators=max_trees, seed=SEED)
        m_lgb_es.fit(X_tr_in_enc, y_tr_in, eval_set=[(X_es_enc, y_es)], eval_metric="average_precision",
                     callbacks=[lgb.early_stopping(50, verbose=False)])
        best_it_lgb = max(50, int(m_lgb_es.best_iteration_))
        m_lgb_refit = lgb.LGBMClassifier(
            n_estimators=best_it_lgb, subsample_freq=1, random_state=SEED, n_jobs=-1, verbose=-1, **lgb_p
        )
        m_lgb_refit.fit(X_tr_full_enc, y_tr_full)
        r = evaluate_predictions(y_ev, m_lgb_refit.predict_proba(X_ev_enc)[:, 1], "LightGBM (tuned)")
        r.update(eval_year=eval_yr, base_rate=float(y_ev.mean()), selected_iter=best_it_lgb)
        rows.append(r)

        # CatBoost native: internal early stop on (eval_yr - 1), refit on 2014..(eval_yr - 1)
        cb_p = boost_cfg["models"]["catboost"]["params"]
        X_tr_in_cb, X_es_cb = _prep_catboost_df(X_tr_in_raw, X_es_raw, feat_cols, cat_cols)
        X_tr_full_cb, X_ev_cb = _prep_catboost_df(X_tr_full_raw, X_ev_raw, feat_cols, cat_cols)
        m_cb_es = CatBoostClassifier(
            iterations=max_trees,
            eval_metric="Logloss",
            early_stopping_rounds=50,
            random_seed=SEED,
            allow_writing_files=False,
            verbose=False,
            thread_count=-1,
            **cb_p,
        )
        m_cb_es.fit(X_tr_in_cb, y_tr_in, cat_features=cat_cols, eval_set=(X_es_cb, y_es), use_best_model=True)
        best_it_cb = max(50, int(m_cb_es.get_best_iteration()) + 1)
        m_cb_refit = CatBoostClassifier(
            iterations=best_it_cb, random_seed=SEED, allow_writing_files=False, verbose=False, thread_count=-1, **cb_p
        )
        m_cb_refit.fit(X_tr_full_cb, y_tr_full, cat_features=cat_cols)
        r = evaluate_predictions(y_ev, m_cb_refit.predict_proba(X_ev_cb)[:, 1], "CatBoost native (tuned)")
        r.update(eval_year=eval_yr, base_rate=float(y_ev.mean()), selected_iter=best_it_cb)
        rows.append(r)

        # Classical models on exact same 2014..(eval_yr - 1) -> eval_yr window
        pre_s = _build_subset_preprocessor(NUMERIC, LOW_CARD, HIGH_CARD, BINARY, True, True)
        X_tr_s = pre_s.fit_transform(add_features(X_tr_full_raw))
        X_ev_s = pre_s.transform(add_features(X_ev_raw))

        rf_c = cls_cfg["random_forest"]
        n_rf = 100 if quick else int(rf_c["n_estimators"])
        _, p_rf = _fit_rf(X_tr_s, y_tr_full, X_ev_s, int(rf_c["min_samples_leaf"]), rf_c["max_features"], n_rf)
        r = evaluate_predictions(y_ev, p_rf, "Random Forest (tuned)")
        r.update(eval_year=eval_yr, base_rate=float(y_ev.mean()), selected_iter=n_rf)
        rows.append(r)

        lr_c = cls_cfg["logistic_regression"]
        _, p_lr = _fit_lr(X_tr_s, y_tr_full, X_ev_s, float(lr_c["C"]), float(lr_c["l1_ratio"]), max_iter=30 if quick else 200)
        r = evaluate_predictions(y_ev, p_lr, "Logistic Regression (tuned)")
        r.update(eval_year=eval_yr, base_rate=float(y_ev.mean()), selected_iter=200)
        rows.append(r)

    return pd.DataFrame(rows)


def plot_temporal_cv(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    palette = {
        "CatBoost native (tuned)": "#1f77b4",
        "XGBoost (tuned)": "#ff7f0e",
        "LightGBM (tuned)": "#2ca02c",
        "Random Forest (tuned)": "#9467bd",
        "Logistic Regression (tuned)": "#d62728",
    }
    years = sorted(df["eval_year"].unique())
    for model_name, grp in df.groupby("model", sort=False):
        grp = grp.sort_values("eval_year")
        ax.plot(grp["eval_year"], grp["pr_auc"], marker="o", linewidth=2.0, label=model_name, color=palette.get(model_name))
    ax.set_xticks(years)
    ax.set_xlabel("Untouched Future Evaluation Year (Expanding Train Window 2014 .. Y−1)")
    ax.set_ylabel("PR-AUC")
    ax.set_title("Consistent Expanding-Window Temporal Validation (Zero Eval-Year Early-Stopping Peek)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=8.5)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# =============================================================================
# 5. Frequency-encoding collision audit on train (2014-2022)
# =============================================================================
def run_frequency_collision_audit() -> dict:
    """Find concrete SPECIES and AIRCRAFT pairs in train with near-equal frequency but very different damage risk."""
    splits = load_split_data("main")
    X_tr, y_tr = splits["train"]
    df_tr = X_tr.copy()
    df_tr["target"] = np.asarray(y_tr, dtype=int)
    n_total = len(df_tr)

    out = {}
    for col in ("SPECIES", "AIRCRAFT"):
        stats = (
            df_tr.dropna(subset=[col])
            .groupby(col)["target"]
            .agg(n="size", damaged="sum", damage_rate="mean")
            .reset_index()
        )
        stats = stats[stats["n"] >= 200].sort_values("n", ascending=False).reset_index(drop=True)
        stats["freq"] = stats["n"] / n_total

        pairs = []
        for i in range(len(stats)):
            for j in range(i + 1, len(stats)):
                n1, n2 = int(stats.loc[i, "n"]), int(stats.loc[j, "n"])
                rel_diff = abs(n1 - n2) / max(n1, n2)
                if rel_diff <= 0.08:
                    r1, r2 = float(stats.loc[i, "damage_rate"]), float(stats.loc[j, "damage_rate"])
                    gap = abs(r1 - r2)
                    if gap >= 0.12:
                        pairs.append({
                            "cat_a": str(stats.loc[i, col]),
                            "n_a": n1,
                            "freq_a": round(float(stats.loc[i, "freq"]), 5),
                            "damage_rate_a": round(r1, 4),
                            "cat_b": str(stats.loc[j, col]),
                            "n_b": n2,
                            "freq_b": round(float(stats.loc[j, "freq"]), 5),
                            "damage_rate_b": round(r2, 4),
                            "freq_rel_diff": round(rel_diff, 4),
                            "damage_rate_gap": round(gap, 4),
                        })
        pairs.sort(key=lambda d: (-d["damage_rate_gap"], d["freq_rel_diff"]))
        out[col] = pairs[:8]
    return out


def main():
    parser = argparse.ArgumentParser(description="Run all professor checkpoint-feedback diagnostics (2014-2024 only).")
    parser.add_argument("--quick", action="store_true", help="Fast smoke-test mode.")
    args = parser.parse_args()

    boost_cfg = _load_json(RESULTS_DIR / "boosting_tuning_best_params.json")
    cls_cfg = _load_json(RESULTS_DIR / "classical_tuning_best_params.json")

    print("1/5 Running pre-impact vs. full feature comparison ...", flush=True)
    preimpact_df, cb_probs_by_set, X_va_raw, y_va = run_preimpact_comparison(boost_cfg, cls_cfg, quick=args.quick)

    print("2/5 Running reporting-completeness vs. risk & full missingness ablation ...", flush=True)
    comp_models_df, ablation_df, slices_df = run_completeness_and_ablation(
        cb_probs_by_set, X_va_raw, y_va, quick=args.quick
    )

    print("3/5 Running duplicate-record sensitivity audit ...", flush=True)
    dup_summary = run_duplicate_audit(boost_cfg, quick=args.quick)

    print("4/5 Running expanding-window temporal CV (strict internal early stopping) ...", flush=True)
    tcv_df = run_temporal_cv(boost_cfg, cls_cfg, quick=args.quick)

    print("5/5 Running frequency-encoding collision audit on train (2014-2022) ...", flush=True)
    collisions = run_frequency_collision_audit()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    preimpact_df.to_csv(RESULTS_DIR / "feedback_preimpact_vs_full.csv", index=False)
    comp_models_df.to_csv(RESULTS_DIR / "feedback_completeness_only.csv", index=False)
    ablation_df.to_csv(RESULTS_DIR / "feedback_missingness_ablation.csv", index=False)
    slices_df.to_csv(RESULTS_DIR / "feedback_completeness_slices.csv", index=False)
    tcv_df.to_csv(RESULTS_DIR / "feedback_temporal_cv.csv", index=False)

    plot_preimpact_vs_full(preimpact_df, FIGURES_DIR / "val_preimpact_vs_full.png")
    plot_completeness_vs_risk(slices_df, comp_models_df, FIGURES_DIR / "val_completeness_vs_risk.png")
    plot_temporal_cv(tcv_df, FIGURES_DIR / "temporal_cv_consistency.png")

    summary = {
        "quick": args.quick,
        "preimpact_vs_full": preimpact_df[
            ["feature_set", "model", "pr_auc", "roc_auc", "brier", "recall_at_p30", "recall_at_p50", "f1_best", "savings_5to1", "savings_10to1"]
        ].to_dict(orient="records"),
        "completeness_only_models": comp_models_df[
            ["model", "pr_auc", "roc_auc", "brier", "recall_at_p30", "f1_best"]
        ].to_dict(orient="records"),
        "missingness_ablation_all_boosting": ablation_df[
            ["model", "pr_auc", "roc_auc", "brier", "f1_best"]
        ].to_dict(orient="records"),
        "matched_completeness_slices": slices_df.to_dict(orient="records"),
        "duplicate_audit": dup_summary,
        "temporal_cv": tcv_df[
            ["eval_year", "base_rate", "model", "pr_auc", "roc_auc", "brier", "selected_iter"]
        ].to_dict(orient="records"),
        "frequency_encoding_collisions": collisions,
    }
    (RESULTS_DIR / "professor_feedback_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("\n=== 1. Pre-impact vs. Full (Validation 2023-2024) ===")
    print(preimpact_df[["feature_set", "model", "pr_auc", "roc_auc", "brier", "savings_5to1", "savings_10to1"]].round(4).to_string(index=False))

    print("\n=== 2a. Completeness-Only Baseline (Zero Feature Values) ===")
    print(comp_models_df[["model", "pr_auc", "roc_auc", "brier", "f1_best"]].round(4).to_string(index=False))

    print("\n=== 2b. Complete Missingness Ablation (All Boosting Models) ===")
    print(ablation_df[["model", "pr_auc", "roc_auc", "brier", "f1_best"]].round(4).to_string(index=False))

    print("\n=== 2c. Matched-Completeness Slice Analysis ===")
    print(slices_df.round(4).to_string(index=False))

    print("\n=== 3. Duplicate-Record Audit (2014-2024) ===")
    for k, v in dup_summary.items():
        if k != "sensitivity_refits":
            print(f"  {k}: {v}")
    print(pd.DataFrame(dup_summary["sensitivity_refits"])[["model", "pr_auc", "roc_auc", "brier"]].round(4).to_string(index=False))

    print("\n=== 4. Expanding-Window Temporal CV (Zero Eval-Year Peek) ===")
    piv = tcv_df.pivot(index="model", columns="eval_year", values="pr_auc")
    piv["mean"] = piv.mean(axis=1)
    print(piv.round(4).to_string())

    print("\n=== 5. Frequency-Encoding Collisions (Train 2014-2022) ===")
    for col, items in collisions.items():
        print(f"  {col}:")
        for it in items[:4]:
            print(f"    {it['cat_a']} (n={it['n_a']}, dmg={it['damage_rate_a']:.1%}) vs {it['cat_b']} (n={it['n_b']}, dmg={it['damage_rate_b']:.1%})")

    print(f"\nSaved summary to {RESULTS_DIR / 'professor_feedback_summary.json'} and figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
