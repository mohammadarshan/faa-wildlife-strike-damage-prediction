"""Controlled experiments addressing final-report reviewer comments (strictly 2014-2024; 2025 untouched).

Run from the repo root:
    .venv/bin/python -m src.reviewer_experiments
    .venv/bin/python -m src.reviewer_experiments --quick

Experiments included:
A. Categorical encoding vs. algorithm ablation (Comment 3):
   Compares CatBoost, XGBoost, and LightGBM on BOTH the shared OHE + frequency-encoded
   matrix and their native categorical representations under the exact common_tuning.py
   protocol (2-fold inner CV 2014-2022 + untouched validation 2023-2024, no early stopping).
B. Controlled missingness & outcome-dependent reporting analysis (Comments 4 & 7):
   1. Strict complete-record cohort: both TRAIN and VALIDATION restricted to strikes where
      all 9 core flight/aircraft/environmental fields are non-missing (zero imputation or
      missingness-indicator pathways in those columns).
   2. Multivariate completeness-propensity quintiles: fits p_comp = P(damage | all 30
      missingness flags) on train and evaluates Full & Pre-impact models WITHIN each
      propensity quintile (controlling for exact multivariate missingness patterns, not
      merely the count of missing fields).
C. Training-era (2014-2022) repair-cost & out-of-service (AOS) context statistics
   (Comment 9): descriptive domain context grounding FN:FP loss ratios 3:1 to 10:1
   (never used as features).
"""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.common_tuning import FOLDS, FINAL, SEED
from src.data_loading import KEEP, ROOT, load_raw, make_target, split_features
from src.evaluation import evaluate_predictions, sanitize_feature_names
from src.preprocessing import BINARY, HIGH_CARD, LOW_CARD, NUMERIC, add_features, build_preprocessor

RESULTS_DIR = ROOT / "reports" / "results"
FIGURES_DIR = ROOT / "reports" / "figures"

POST_IMPACT_COLS = {"SPECIES", "SIZE", "species_unknown"}
CORE_COMPLETE_COLS = [
    "HEIGHT", "SPEED", "SKY", "PHASE_OF_FLIGHT", "TIME_OF_DAY",
    "DISTANCE", "AC_MASS", "TYPE_ENG", "NUM_ENGS",
]


def _load_common_params() -> dict:
    p = RESULTS_DIR / "common_tuning_best_params.json"
    if not p.exists():
        raise FileNotFoundError(f"Missing {p}. Run `python -m src.common_tuning` first.")
    return json.loads(p.read_text())


def _prep_native_cat_frames(X_tr: pd.DataFrame, X_ev: pd.DataFrame, feat_cols: list[str], cat_cols: list[str], as_category: bool = False):
    F_tr = X_tr[feat_cols].copy()
    F_ev = X_ev[feat_cols].copy()
    for col in cat_cols:
        s_tr = F_tr[col].astype(object).where(F_tr[col].notna(), "(blank)").astype(str)
        s_ev = F_ev[col].astype(object).where(F_ev[col].notna(), "(blank)").astype(str)
        if as_category:
            cats = pd.Index(s_tr.unique()).union(pd.Index(["(unseen)"]))
            F_tr[col] = pd.Categorical(s_tr, categories=cats)
            F_ev[col] = pd.Categorical(s_ev.where(s_ev.isin(cats), "(unseen)"), categories=cats)
        else:
            F_tr[col] = s_tr
            F_ev[col] = s_ev
    return F_tr, F_ev


# =============================================================================
# Experiment A: Controlled categorical encoding vs. algorithm ablation
# =============================================================================
def run_encoding_ablation(X: pd.DataFrame, y: np.ndarray, year: np.ndarray, common_params: dict, quick: bool = False) -> pd.DataFrame:
    """Compare shared OHE+freq encoding vs. native categoricals for XGB, LGB, and CatBoost."""
    cat_cols = LOW_CARD + HIGH_CARD
    feat_cols = NUMERIC + cat_cols + BINARY

    xgb_cfg = dict(common_params["xgb"]["best_config"])
    lgb_cfg = dict(common_params["lgb"]["best_config"])
    cb_cfg = dict(common_params["cb"]["best_config"])
    if quick:
        xgb_cfg["n_estimators"] = 100
        lgb_cfg["n_estimators"] = 100
        cb_cfg["iterations"] = 100

    def _eval_split(tr_mask, ev_mask):
        X_tr_raw, y_tr = X.loc[tr_mask], y[tr_mask]
        X_ev_raw, y_ev = X.loc[ev_mask], y[ev_mask]

        # 1. Shared OHE + frequency matrix
        pre = build_preprocessor(add_missing_indicators=True, scale=False)
        X_tr_enc = sanitize_feature_names(pre.fit_transform(X_tr_raw))
        X_ev_enc = sanitize_feature_names(pre.transform(X_ev_raw))

        # 2. Native categorical frames (string for CatBoost, pandas category for XGB/LGB)
        X_tr_cb, X_ev_cb = _prep_native_cat_frames(X_tr_raw, X_ev_raw, feat_cols, cat_cols, as_category=False)
        X_tr_cat, X_ev_cat = _prep_native_cat_frames(X_tr_raw, X_ev_raw, feat_cols, cat_cols, as_category=True)

        preds = {}

        # XGBoost (OHE+freq)
        m = xgb.XGBClassifier(tree_method="hist", eval_metric="aucpr", random_state=SEED, n_jobs=-1, **xgb_cfg)
        m.fit(X_tr_enc, y_tr, verbose=False)
        preds[("XGBoost", "OHE + frequency")] = m.predict_proba(X_ev_enc)[:, 1]

        # XGBoost (native categorical)
        m = xgb.XGBClassifier(
            tree_method="hist", enable_categorical=True, max_cat_to_onehot=4,
            eval_metric="aucpr", random_state=SEED, n_jobs=-1, **xgb_cfg
        )
        m.fit(X_tr_cat, y_tr, verbose=False)
        preds[("XGBoost", "Native categorical")] = m.predict_proba(X_ev_cat)[:, 1]

        # LightGBM (OHE+freq)
        m = lgb.LGBMClassifier(subsample_freq=1, random_state=SEED, n_jobs=-1, verbose=-1, **lgb_cfg)
        m.fit(X_tr_enc, y_tr)
        preds[("LightGBM", "OHE + frequency")] = m.predict_proba(X_ev_enc)[:, 1]

        # LightGBM (native categorical)
        m = lgb.LGBMClassifier(subsample_freq=1, random_state=SEED, n_jobs=-1, verbose=-1, **lgb_cfg)
        m.fit(X_tr_cat, y_tr)
        preds[("LightGBM", "Native categorical")] = m.predict_proba(X_ev_cat)[:, 1]

        # CatBoost (shared OHE+freq)
        m = CatBoostClassifier(eval_metric="Logloss", random_seed=SEED, allow_writing_files=False, verbose=False, thread_count=-1, **cb_cfg)
        m.fit(X_tr_enc, y_tr)
        preds[("CatBoost", "OHE + frequency")] = m.predict_proba(X_ev_enc)[:, 1]

        # CatBoost (native categorical)
        m = CatBoostClassifier(eval_metric="Logloss", random_seed=SEED, allow_writing_files=False, verbose=False, thread_count=-1, **cb_cfg)
        m.fit(X_tr_cb, y_tr, cat_features=cat_cols)
        preds[("CatBoost", "Native categorical")] = m.predict_proba(X_ev_cb)[:, 1]

        return y_ev, preds

    # Inner 2-fold expanding-window CV (2014-2018 -> 2019-2020; 2014-2020 -> 2021-2022)
    fold_aps = {}
    for fold_name, (tr_span, ev_span) in FOLDS.items():
        tr_m = (year >= tr_span[0]) & (year <= tr_span[1])
        ev_m = (year >= ev_span[0]) & (year <= ev_span[1])
        y_ev, preds = _eval_split(tr_m, ev_m)
        for key, p in preds.items():
            fold_aps.setdefault(key, []).append(float(average_precision_score(y_ev, p)))

    # Final validation (2014-2022 -> 2023-2024)
    tr_m = (year >= FINAL["train"][0]) & (year <= FINAL["train"][1])
    va_m = (year >= FINAL["validation"][0]) & (year <= FINAL["validation"][1])
    y_va, val_preds = _eval_split(tr_m, va_m)

    rows = []
    for (alg, enc), p in val_preds.items():
        r = evaluate_predictions(y_va, p, f"{alg} ({enc})")
        r["algorithm"] = alg
        r["encoding"] = enc
        r["inner_cv_pr_auc"] = float(np.mean(fold_aps[(alg, enc)]))
        rows.append(r)

    return pd.DataFrame(rows)


def plot_encoding_ablation(df: pd.DataFrame, path: Path) -> None:
    algs = ["CatBoost", "XGBoost", "LightGBM"]
    enc_df = df[df["encoding"] == "OHE + frequency"].set_index("algorithm").loc[algs]
    nat_df = df[df["encoding"] == "Native categorical"].set_index("algorithm").loc[algs]

    x = np.arange(len(algs))
    w = 0.34
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8))

    for ax, col, title, ylabel in [
        (axes[0], "inner_cv_pr_auc", "Inner Expanding-Window CV (2019–2022)", "Mean Inner-CV PR-AUC"),
        (axes[1], "pr_auc", "Untouched Validation (2023–2024)", "Validation PR-AUC"),
    ]:
        ax.bar(x - w / 2, enc_df[col], w, label="Shared OHE + frequency encoding", color="#ff7f0e")
        ax.bar(x + w / 2, nat_df[col], w, label="Native categorical handling", color="#1f77b4")
        for i in range(len(algs)):
            ax.text(x[i] - w / 2, enc_df[col].iloc[i] + 0.004, f"{enc_df[col].iloc[i]:.4f}", ha="center", fontsize=8.5)
            ax.text(x[i] + w / 2, nat_df[col].iloc[i] + 0.004, f"{nat_df[col].iloc[i]:.4f}", ha="center", fontsize=8.5)
        ax.set_xticks(x)
        ax.set_xticklabels(algs)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(0.35, max(enc_df[col].max(), nat_df[col].max()) + 0.035)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8.5)

    fig.suptitle("Separating Categorical Encoding Effect from Model-Family Effect (Common Protocol)", fontsize=12.5)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# =============================================================================
# Experiment B: Strict complete-record cohort + multivariate completeness-propensity quintiles
# =============================================================================
def _build_all_missing_flags(X_raw: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = {f"isna_{c}": X_raw[c].isna().astype(np.float32).to_numpy() for c in cols}
    mat = pd.DataFrame(out, index=X_raw.index)
    mat["n_missing"] = mat.sum(axis=1)
    return mat


def run_controlled_missingness_study(
    X_raw: pd.DataFrame,
    X_feat: pd.DataFrame,
    y: np.ndarray,
    year: np.ndarray,
    common_params: dict,
    quick: bool = False,
):
    """Run (B1) complete-record train+eval cohort and (B2) multivariate completeness-propensity quintiles."""
    tr_mask = (year >= FINAL["train"][0]) & (year <= FINAL["train"][1])
    va_mask = (year >= FINAL["validation"][0]) & (year <= FINAL["validation"][1])

    cb_cfg = dict(common_params["cb"]["best_config"])
    xgb_cfg = dict(common_params["xgb"]["best_config"])
    if quick:
        cb_cfg["iterations"] = 100
        xgb_cfg["n_estimators"] = 100

    # --- B1: Strict complete-record cohort (both TRAIN and VALIDATION restricted to 0 missing core fields) ---
    core_complete = X_raw[CORE_COMPLETE_COLS].notna().all(axis=1).to_numpy()
    tr_cc = tr_mask & core_complete
    va_cc = va_mask & core_complete
    y_tr_cc, y_va_cc = y[tr_cc], y[va_cc]
    cc_base_rate = float(y_va_cc.mean())

    cc_rows = []
    for label, drop_post in [("Full (no missingness in core fields)", False), ("Pre-impact (no SPECIES/SIZE, no core missingness)", True)]:
        low_c = [c for c in LOW_CARD if not (drop_post and c in POST_IMPACT_COLS)]
        high_c = [c for c in HIGH_CARD if not (drop_post and c in POST_IMPACT_COLS)]
        bin_c = [c for c in BINARY if not (drop_post and c in POST_IMPACT_COLS)]
        cat_cols = low_c + high_c
        feat_cols = NUMERIC + cat_cols + bin_c

        X_tr_cb, X_va_cb = _prep_native_cat_frames(X_feat.loc[tr_cc], X_feat.loc[va_cc], feat_cols, cat_cols, as_category=False)
        m_cb = CatBoostClassifier(eval_metric="Logloss", random_seed=SEED, allow_writing_files=False, verbose=False, thread_count=-1, **cb_cfg)
        m_cb.fit(X_tr_cb, y_tr_cc, cat_features=cat_cols)
        p_cb = m_cb.predict_proba(X_va_cb)[:, 1]
        ap = float(average_precision_score(y_va_cc, p_cb))
        cc_rows.append({
            "cohort": "Strict complete-record (train & val: 0/9 core fields blank)",
            "model": f"CatBoost native — {label}",
            "n_train": int(tr_cc.sum()),
            "n_val": int(va_cc.sum()),
            "val_damaged": int(y_va_cc.sum()),
            "val_damage_rate": cc_base_rate,
            "pr_auc": ap,
            "lift": ap / cc_base_rate,
            "roc_auc": float(roc_auc_score(y_va_cc, p_cb)),
            "brier": float(brier_score_loss(y_va_cc, p_cb)),
        })

    # Residual missingness-only baseline inside the complete-record cohort (only non-core columns like PRECIPITATION/WARNED/RUNWAY)
    non_core_cols = [c for c in KEEP if c not in CORE_COMPLETE_COLS and X_raw.loc[tr_cc, c].isna().any()]
    X_tr_rem = _build_all_missing_flags(X_raw.loc[tr_cc], non_core_cols)
    X_va_rem = _build_all_missing_flags(X_raw.loc[va_cc], non_core_cols)
    m_rem = lgb.LGBMClassifier(n_estimators=100 if quick else 300, learning_rate=0.05, num_leaves=31, random_state=SEED, n_jobs=-1, verbose=-1)
    m_rem.fit(X_tr_rem, y_tr_cc)
    p_rem = m_rem.predict_proba(X_va_rem)[:, 1]
    ap_rem = float(average_precision_score(y_va_cc, p_rem))
    cc_rows.append({
        "cohort": "Strict complete-record (train & val: 0/9 core fields blank)",
        "model": "Residual non-core missingness only (LightGBM)",
        "n_train": int(tr_cc.sum()),
        "n_val": int(va_cc.sum()),
        "val_damaged": int(y_va_cc.sum()),
        "val_damage_rate": cc_base_rate,
        "pr_auc": ap_rem,
        "lift": ap_rem / cc_base_rate,
        "roc_auc": float(roc_auc_score(y_va_cc, p_rem)),
        "brier": float(brier_score_loss(y_va_cc, p_rem)),
    })

    complete_cohort_df = pd.DataFrame(cc_rows)

    # --- B2: Multivariate completeness-propensity quintiles (controlling for ALL 30 missingness flags) ---
    all_blank_cols = [c for c in KEEP if X_raw.loc[tr_mask, c].isna().any()]
    X_tr_miss = _build_all_missing_flags(X_raw.loc[tr_mask], all_blank_cols)
    X_va_miss = _build_all_missing_flags(X_raw.loc[va_mask], all_blank_cols)
    y_tr, y_va = y[tr_mask], y[va_mask]

    m_prop = lgb.LGBMClassifier(n_estimators=150 if quick else 400, learning_rate=0.03, num_leaves=31, random_state=SEED, n_jobs=-1, verbose=-1)
    m_prop.fit(X_tr_miss, y_tr)
    p_comp_va = m_prop.predict_proba(X_va_miss)[:, 1]

    # Full and Pre-impact CatBoost native predictions on validation (common protocol, fitted on 2014-2022)
    full_cat = LOW_CARD + HIGH_CARD
    full_feats = NUMERIC + full_cat + BINARY
    X_tr_full, X_va_full = _prep_native_cat_frames(X_feat.loc[tr_mask], X_feat.loc[va_mask], full_feats, full_cat, as_category=False)
    m_full = CatBoostClassifier(eval_metric="Logloss", random_seed=SEED, allow_writing_files=False, verbose=False, thread_count=-1, **cb_cfg)
    m_full.fit(X_tr_full, y_tr, cat_features=full_cat)
    p_full_va = m_full.predict_proba(X_va_full)[:, 1]

    pre_low = [c for c in LOW_CARD if c not in POST_IMPACT_COLS]
    pre_high = [c for c in HIGH_CARD if c not in POST_IMPACT_COLS]
    pre_cat = pre_low + pre_high
    pre_feats = NUMERIC + pre_cat
    # Use independently tuned pre-impact CatBoost config if available, else common config
    pre_params_path = RESULTS_DIR / "common_tuning_best_params_preimpact.json"
    cb_pre_cfg = dict(json.loads(pre_params_path.read_text())["cb"]["best_config"]) if pre_params_path.exists() else dict(cb_cfg)
    if quick:
        cb_pre_cfg["iterations"] = 100
    X_tr_pre, X_va_pre = _prep_native_cat_frames(X_feat.loc[tr_mask], X_feat.loc[va_mask], pre_feats, pre_cat, as_category=False)
    m_pre = CatBoostClassifier(eval_metric="Logloss", random_seed=SEED, allow_writing_files=False, verbose=False, thread_count=-1, **cb_pre_cfg)
    m_pre.fit(X_tr_pre, y_tr, cat_features=pre_cat)
    p_pre_va = m_pre.predict_proba(X_va_pre)[:, 1]

    # Stratify validation into 5 equal-count quintiles of multivariate completeness propensity p_comp_va
    quintiles = pd.qcut(pd.Series(p_comp_va).rank(method="first"), q=5, labels=["Q1 (lowest)", "Q2", "Q3", "Q4", "Q5 (highest)"])
    prop_rows = []
    for q_label in ["Q1 (lowest)", "Q2", "Q3", "Q4", "Q5 (highest)"]:
        mask = (quintiles == q_label).to_numpy()
        ys = y_va[mask]
        rate = float(ys.mean())
        for mname, probs in [
            ("CatBoost native (Full)", p_full_va[mask]),
            ("CatBoost native (Pre-impact)", p_pre_va[mask]),
            ("Completeness propensity only", p_comp_va[mask]),
        ]:
            has_both = (ys.sum() > 0) and (ys.sum() < len(ys))
            ap = float(average_precision_score(ys, probs)) if has_both else None
            roc = float(roc_auc_score(ys, probs)) if has_both else None
            prop_rows.append({
                "propensity_quintile": q_label,
                "n": int(mask.sum()),
                "damaged": int(ys.sum()),
                "damage_rate": rate,
                "mean_p_comp": float(p_comp_va[mask].mean()),
                "model": mname,
                "pr_auc": ap,
                "lift": (ap / rate) if (ap is not None and rate > 0) else None,
                "roc_auc": roc,
            })

    propensity_df = pd.DataFrame(prop_rows)
    return complete_cohort_df, propensity_df


def plot_completeness_propensity(propensity_df: pd.DataFrame, complete_cohort_df: pd.DataFrame, path: Path) -> None:
    all_q = ["Q1 (lowest)", "Q2", "Q3", "Q4", "Q5 (highest)"]
    valid_q = [q for q in all_q if propensity_df.loc[propensity_df["propensity_quintile"] == q, "damaged"].iloc[0] > 0]
    skipped = [q for q in all_q if q not in valid_q]
    models = ["CatBoost native (Full)", "CatBoost native (Pre-impact)", "Completeness propensity only"]
    colors = ["#1f77b4", "#ff7f0e", "#7f7f7f"]

    x = np.arange(len(valid_q))
    w = 0.25
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4))

    for idx, (m, c) in enumerate(zip(models, colors)):
        sub = propensity_df[propensity_df["model"] == m].set_index("propensity_quintile").loc[valid_q]
        axes[0].bar(x + (idx - 1) * w, sub["roc_auc"], w, label=m, color=c)
        axes[1].bar(x + (idx - 1) * w, sub["lift"], w, label=m, color=c)
        for i in range(len(valid_q)):
            axes[0].text(x[i] + (idx - 1) * w, sub["roc_auc"].iloc[i] + 0.01, f"{sub['roc_auc'].iloc[i]:.2f}", ha="center", fontsize=8)
            axes[1].text(x[i] + (idx - 1) * w, sub["lift"].iloc[i] + 0.25, f"{sub['lift'].iloc[i]:.1f}x", ha="center", fontsize=8)

    axes[0].axhline(0.5, color="red", linestyle="--", linewidth=1.0, label="No skill (0.50)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(valid_q, fontsize=8.5)
    axes[0].set_xlabel("Multivariate Missingness Propensity Quintile (All 30 Missingness Flags)")
    axes[0].set_ylabel("Within-Quintile ROC-AUC")
    axes[0].set_ylim(0.42, 0.96)
    axes[0].set_title("Within-Quintile ROC-AUC (Exact Missingness Risk Controlled)")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8, loc="upper left")

    axes[1].axhline(1.0, color="red", linestyle="--", linewidth=1.0, label="No skill (1.0x)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(valid_q, fontsize=8.5)
    axes[1].set_xlabel("Multivariate Missingness Propensity Quintile (All 30 Missingness Flags)")
    axes[1].set_ylabel("Within-Quintile PR-AUC Lift")
    axes[1].set_title("Within-Quintile PR-AUC Lift (PR-AUC / Quintile Damage Rate)")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8, loc="upper right")

    cc_full = complete_cohort_df.iloc[0]
    cc_pre = complete_cohort_df.iloc[1]
    note = ""
    if skipped:
        q0 = skipped[0]
        n0 = int(propensity_df.loc[propensity_df["propensity_quintile"] == q0, "n"].iloc[0])
        note = f" | {q0}: n={n0:,}, 0 damaging strikes (omitted)"
    fig.suptitle(
        f"Controlled Missingness Study — Complete-Record Cohort: Full={cc_full['pr_auc']:.3f} ({cc_full['lift']:.1f}x), "
        f"Pre-impact={cc_pre['pr_auc']:.3f} ({cc_pre['lift']:.1f}x){note}",
        fontsize=10.8,
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# =============================================================================
# Experiment C: Training-era (2014-2022) repair-cost & AOS context (never features)
# =============================================================================
def run_cost_context_stats(df: pd.DataFrame) -> dict:
    yr = pd.to_numeric(df["INCIDENT_YEAR"], errors="coerce")
    tr = df[yr.between(FINAL["train"][0], FINAL["train"][1])].copy()
    tr["target"] = make_target(tr)
    dmg = tr[tr["target"] == 1]

    out = {"train_years": "2014-2022", "n_train_damaging": int(len(dmg)), "fields": {}}
    for col in ("COST_REPAIRS_INFL_ADJ", "COST_OTHER_INFL_ADJ", "AOS"):
        s = pd.to_numeric(dmg[col], errors="coerce").dropna()
        pos = s[s > 0]
        out["fields"][col] = {
            "n_nonnull": int(len(s)),
            "n_positive": int(len(pos)),
            "pct_damaging_reporting_positive": round(100.0 * len(pos) / max(1, len(dmg)), 2),
            "median_positive": round(float(pos.median()), 1) if len(pos) else None,
            "q25_positive": round(float(pos.quantile(0.25)), 1) if len(pos) else None,
            "q75_positive": round(float(pos.quantile(0.75)), 1) if len(pos) else None,
            "q90_positive": round(float(pos.quantile(0.90)), 1) if len(pos) else None,
            "mean_positive": round(float(pos.mean()), 1) if len(pos) else None,
        }
    return out


def main():
    parser = argparse.ArgumentParser(description="Controlled experiments for final-report reviewer comments.")
    parser.add_argument("--quick", action="store_true", help="Fast smoke-test mode (100 trees).")
    args = parser.parse_args()

    common_params = _load_common_params()
    df = load_raw()
    df["target"] = make_target(df)
    X_raw, y_s, _ = split_features(df)
    X_feat = add_features(X_raw)
    y = np.asarray(y_s, dtype=int)
    year = pd.to_numeric(df["INCIDENT_YEAR"], errors="coerce").to_numpy()

    print("A/C Running controlled categorical encoding vs. algorithm ablation ...", flush=True)
    enc_df = run_encoding_ablation(X_feat, y, year, common_params, quick=args.quick)

    print("B/C Running strict complete-record cohort & multivariate completeness-propensity study ...", flush=True)
    complete_cohort_df, propensity_df = run_controlled_missingness_study(
        X_raw, X_feat, y, year, common_params, quick=args.quick
    )

    print("C/C Computing training-era (2014-2022) repair-cost & AOS domain context ...", flush=True)
    cost_context = run_cost_context_stats(df)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    enc_df.to_csv(RESULTS_DIR / "reviewer_encoding_ablation.csv", index=False)
    complete_cohort_df.to_csv(RESULTS_DIR / "reviewer_complete_cohort.csv", index=False)
    propensity_df.to_csv(RESULTS_DIR / "reviewer_propensity_quintiles.csv", index=False)

    plot_encoding_ablation(enc_df, FIGURES_DIR / "val_encoding_ablation.png")
    plot_completeness_propensity(propensity_df, complete_cohort_df, FIGURES_DIR / "val_completeness_propensity_deciles.png")

    summary = {
        "quick": args.quick,
        "encoding_ablation": enc_df[
            ["algorithm", "encoding", "inner_cv_pr_auc", "pr_auc", "roc_auc", "brier", "recall_at_p30", "recall_at_p50", "f1_best"]
        ].to_dict(orient="records"),
        "complete_record_cohort": complete_cohort_df.to_dict(orient="records"),
        "completeness_propensity_quintiles": propensity_df.to_dict(orient="records"),
        "train_cost_aos_context": cost_context,
    }
    (RESULTS_DIR / "reviewer_experiments_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("\n=== Exp A: Categorical Encoding vs. Algorithm Ablation ===")
    print(enc_df[["algorithm", "encoding", "inner_cv_pr_auc", "pr_auc", "roc_auc", "brier"]].round(4).to_string(index=False))

    print("\n=== Exp B1: Strict Complete-Record Cohort (Train & Val: 0/9 Core Fields Blank) ===")
    print(complete_cohort_df[["model", "n_train", "n_val", "val_damage_rate", "pr_auc", "lift", "roc_auc", "brier"]].round(4).to_string(index=False))

    print("\n=== Exp B2: Multivariate Completeness-Propensity Quintiles ===")
    print(propensity_df[["propensity_quintile", "n", "damage_rate", "model", "pr_auc", "lift", "roc_auc"]].round(4).to_string(index=False))

    print("\n=== Exp C: Training-Era (2014-2022) Repair Cost & AOS Context (Damaging Strikes) ===")
    for col, stats in cost_context["fields"].items():
        print(f"  {col}: {stats}")

    print(f"\nSaved summary to {RESULTS_DIR / 'reviewer_experiments_summary.json'} and figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
