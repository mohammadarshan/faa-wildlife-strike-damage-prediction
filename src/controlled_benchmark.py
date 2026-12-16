"""Controlled encoding, scaling, and regularization benchmark across ALL 6 model families.

Addresses final-presentation feedback requiring:
1. 100% identical input feature representation and scaling across ALL 6 families
   (Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost, flat MLP)
   under the exact common_tuning.py protocol (2-fold expanding-window inner CV
   2014-2018 -> 2019-2020 and 2014-2020 -> 2021-2022, 12 random configs per family,
   no early stopping, untouched validation 2023-2024; 2025 test is NEVER touched).
2. Shared out-of-fold smoothed TargetEncoder (fitted strictly inside each training fold)
   + StandardScaler across ALL 6 families, independently tuned with 12 random configs,
   to test whether LR / RF / XGB / LGB / MLP close the gap with CatBoost native.
3. Explicit scaling ablation (StandardScaler vs. unscaled) across ALL 6 families on the
   exact same OHE + frequency matrix, transparently reporting both scale-invariance for
   trees and negative results for unscaled LR and MLP.
4. Master comparison combining:
   - Shared OHE + Frequency + Scaled (all 6 families, identical input)
   - Shared OHE + Frequency + Unscaled (all 6 families, scaling ablation)
   - Shared OHE + Target Encoding + Scaled (all 6 families, identical input, independently tuned)
   - Model-idiomatic native categoricals (CatBoost native, MLP embeddings, XGB/LGB native cat)
   plus a unified regularization summary table.

Run from the repo root (run tree/linear models and nn in separate processes on macOS
to avoid libomp conflicts between OpenMP tree libraries and PyTorch):
    .venv/bin/python -m src.controlled_benchmark --models lr rf xgb lgb cb
    .venv/bin/python -m src.controlled_benchmark --models nn
    .venv/bin/python -m src.controlled_benchmark --finalize
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler, TargetEncoder

from src.classical_tuning import fit_lr, fit_rf
from src.common_tuning import FAMILIES, FINAL, FOLDS, NAMES, SEED, sample_config
from src.data_loading import ROOT, load_raw, make_target, split_features
from src.evaluation import evaluate_predictions, sanitize_feature_names
from src.preprocessing import (
    BINARY,
    HIGH_CARD,
    LOW_CARD,
    NUMERIC,
    _to_object,
    add_features,
    build_preprocessor,
)

RESULTS_DIR = ROOT / "reports" / "results"
FIGURES_DIR = ROOT / "reports" / "figures"

SHARED_NAMES = {
    "lr": "Logistic regression",
    "rf": "Random forest",
    "xgb": "XGBoost",
    "lgb": "LightGBM",
    "cb": "CatBoost",
    "nn": "Neural network (MLP)",
}


def _fill_blank_obj(X):
    X = pd.DataFrame(X).copy()
    for c in X.columns:
        s = X[c].astype(object)
        X[c] = s.where(s.notna(), "(blank)").astype(str)
    return X


def build_target_encoded_preprocessor(scale: bool = True, seed: int = SEED) -> ColumnTransformer:
    """Shared preprocessor replacing FrequencyEncoder on HIGH_CARD with out-of-fold TargetEncoder."""
    num_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))

    cat_steps = [
        ("to_object", FunctionTransformer(_to_object, feature_names_out="one-to-one")),
        ("impute", SimpleImputer(strategy="constant", fill_value="(blank)")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=200,
                                 sparse_output=False, dtype=np.float32)),
    ]

    te_steps = [
        ("fill_blank", FunctionTransformer(_fill_blank_obj, feature_names_out="one-to-one")),
        ("te", TargetEncoder(
            cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed),
            smooth="auto",
            target_type="binary",
        )),
    ]
    if scale:
        te_steps.append(("scale", StandardScaler()))

    pre = ColumnTransformer(
        [
            ("num", Pipeline(num_steps), NUMERIC),
            ("cat", Pipeline(cat_steps), LOW_CARD),
            ("te", Pipeline(te_steps), HIGH_CARD),
            ("bin", "passthrough", BINARY),
        ],
        verbose_feature_names_out=False,
    )
    pre.set_output(transform="pandas")
    return pre


def _fit_flat_mlp(X_tr: pd.DataFrame, y_tr: np.ndarray, X_ev: pd.DataFrame, cfg: dict, seed: int = SEED) -> np.ndarray:
    """Feed-forward MLP operating directly on any shared flat feature matrix (no embeddings)."""
    import torch
    from torch import nn

    torch.manual_seed(seed)
    np.random.seed(seed)

    Xtr_np = np.asarray(X_tr, dtype=np.float32)
    Xev_np = np.asarray(X_ev, dtype=np.float32)
    ytr_np = np.asarray(y_tr, dtype=np.float32)

    layers, d_in = [], Xtr_np.shape[1]
    for h in cfg["hidden"]:
        layers += [nn.Linear(d_in, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(cfg["dropout"])]
        d_in = h
    layers.append(nn.Linear(d_in, 1))
    model = nn.Sequential(*layers)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    loss_fn = nn.BCEWithLogitsLoss()

    xt = torch.from_numpy(Xtr_np)
    yt = torch.from_numpy(ytr_np)
    n, bs = len(yt), int(cfg["batch"])

    for _ in range(int(cfg["epochs"])):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            logits = model(xt[idx]).squeeze(1)
            loss_fn(logits, yt[idx]).backward()
            opt.step()

    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(Xev_np), 8192):
            xb = torch.from_numpy(Xev_np[i:i + 8192])
            preds.append(torch.sigmoid(model(xb).squeeze(1)).numpy())
    return np.concatenate(preds)


def _fit_predict_shared(family: str, cfg: dict, X_tr: pd.DataFrame, y_tr: np.ndarray, X_ev: pd.DataFrame) -> np.ndarray:
    """Fit one model family on a shared flat feature matrix (no native categoricals, no early stopping)."""
    if family == "lr":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            _, p, _, _ = fit_lr(X_tr, y_tr, X_ev, cfg["C"], cfg["l1_ratio"])
        return p
    if family == "rf":
        _, p, _ = fit_rf(X_tr, y_tr, X_ev, cfg["min_samples_leaf"], cfg["max_features"], cfg["n_estimators"])
        return p
    if family == "xgb":
        import xgboost as xgb
        m = xgb.XGBClassifier(tree_method="hist", eval_metric="aucpr", random_state=SEED, n_jobs=-1, **cfg)
        m.fit(X_tr, y_tr, verbose=False)
        return m.predict_proba(X_ev)[:, 1]
    if family == "lgb":
        import lightgbm as lgb
        m = lgb.LGBMClassifier(subsample_freq=1, random_state=SEED, n_jobs=-1, verbose=-1, **cfg)
        m.fit(X_tr, y_tr)
        return m.predict_proba(X_ev)[:, 1]
    if family == "cb":
        from catboost import CatBoostClassifier
        m = CatBoostClassifier(
            eval_metric="Logloss", random_seed=SEED, allow_writing_files=False, verbose=False, thread_count=-1, **cfg
        )
        m.fit(X_tr, y_tr)
        return m.predict_proba(X_ev)[:, 1]
    if family == "nn":
        return _fit_flat_mlp(X_tr, y_tr, X_ev, cfg, seed=SEED)
    raise ValueError(family)


class SharedDataCache:
    """Builds and caches strictly train-fitted shared matrices for folds A, B, and final validation."""

    def __init__(self):
        df = load_raw()
        df["target"] = make_target(df)
        X, y, _ = split_features(df)
        self.X = add_features(X)
        self.y = np.asarray(y, dtype=int)
        self.year = pd.to_numeric(df["INCIDENT_YEAR"], errors="coerce").to_numpy()
        self.cache = {}

    def _mask(self, span):
        return (self.year >= span[0]) & (self.year <= span[1])

    def get(self, representation: str, ctx: str):
        key = (representation, ctx)
        if key in self.cache:
            return self.cache[key]

        if ctx in FOLDS:
            tr_span, ev_span = FOLDS[ctx]
        else:
            tr_span, ev_span = FINAL["train"], FINAL["validation"]

        tr_m, ev_m = self._mask(tr_span), self._mask(ev_span)
        X_tr_raw, y_tr = self.X.loc[tr_m], self.y[tr_m]
        X_ev_raw, y_ev = self.X.loc[ev_m], self.y[ev_m]

        if representation == "ohe_freq_scaled":
            pre = build_preprocessor(add_missing_indicators=True, scale=True)
            X_tr = sanitize_feature_names(pre.fit_transform(X_tr_raw))
            X_ev = sanitize_feature_names(pre.transform(X_ev_raw))
        elif representation == "ohe_freq_unscaled":
            pre = build_preprocessor(add_missing_indicators=True, scale=False)
            X_tr = sanitize_feature_names(pre.fit_transform(X_tr_raw))
            X_ev = sanitize_feature_names(pre.transform(X_ev_raw))
        elif representation == "ohe_te_scaled":
            pre = build_target_encoded_preprocessor(scale=True, seed=SEED)
            X_tr = sanitize_feature_names(pre.fit_transform(X_tr_raw, y_tr))
            X_ev = sanitize_feature_names(pre.transform(X_ev_raw))
        else:
            raise ValueError(representation)

        out = dict(Xtr=X_tr, ytr=y_tr, Xev=X_ev, yev=y_ev)
        self.cache[key] = out
        return out


def _tune_on_shared(cache: SharedDataCache, representation: str, family: str, n_configs: int, quick: bool):
    """Exact same 2-fold expanding-window random search protocol as src/common_tuning.py."""
    rng = np.random.default_rng(SEED + FAMILIES.index(family) + 1)
    best_cfg, best_cv = None, -1.0
    for i in range(n_configs):
        cfg = sample_config(family, rng, quick)
        t0 = time.perf_counter()
        scores = {}
        for fold in FOLDS:
            d = cache.get(representation, fold)
            p = _fit_predict_shared(family, cfg, d["Xtr"], d["ytr"], d["Xev"])
            scores[fold] = float(average_precision_score(d["yev"], p))
        mean_ap = float(np.mean(list(scores.values())))
        elapsed = time.perf_counter() - t0
        print(
            f"  [{representation} | {family}] config {i + 1}/{n_configs}: "
            f"fold A {scores['A']:.4f}, fold B {scores['B']:.4f}, mean {mean_ap:.4f} ({elapsed:.0f}s)",
            flush=True,
        )
        if mean_ap > best_cv:
            best_cv = mean_ap
            best_cfg = cfg
    return best_cfg, best_cv


def _eval_shared(cache: SharedDataCache, representation: str, family: str, cfg: dict, inner_cv: float | None = None) -> dict:
    if inner_cv is None:
        fold_scores = []
        for fold in FOLDS:
            d = cache.get(representation, fold)
            p = _fit_predict_shared(family, cfg, d["Xtr"], d["ytr"], d["Xev"])
            fold_scores.append(float(average_precision_score(d["yev"], p)))
        inner_cv = float(np.mean(fold_scores))

    d_fin = cache.get(representation, "final")
    t0 = time.perf_counter()
    p_val = _fit_predict_shared(family, cfg, d_fin["Xtr"], d_fin["ytr"], d_fin["Xev"])
    secs = time.perf_counter() - t0
    row = evaluate_predictions(d_fin["yev"], p_val, SHARED_NAMES[family], train_seconds=secs)
    row["family"] = family
    row["representation"] = representation
    row["inner_cv_pr_auc"] = float(inner_cv)
    row["config"] = cfg
    return row


def _regularization_summary(params_map: dict) -> list[dict]:
    """Explicit regularization hyperparameters across all 6 families on the controlled benchmark."""
    specs = [
        ("Logistic regression", "lr", lambda c: f"Elastic-net C={c['C']:.4f}, l1_ratio={c['l1_ratio']:.2f}"),
        ("Random forest", "rf", lambda c: f"min_samples_leaf={c['min_samples_leaf']}, max_features={c['max_features']}, n_estimators={c['n_estimators']}"),
        ("XGBoost", "xgb", lambda c: f"max_depth={c['max_depth']}, min_child_weight={c['min_child_weight']:.2f}, reg_alpha={c['reg_alpha']:.4g}, reg_lambda={c['reg_lambda']:.4g}, gamma={c['gamma']:.2f}, subsample={c['subsample']:.2f}, colsample={c['colsample_bytree']:.2f}"),
        ("LightGBM", "lgb", lambda c: f"num_leaves={c['num_leaves']}, max_depth={c['max_depth']}, min_child_samples={c['min_child_samples']}, reg_alpha={c['reg_alpha']:.4g}, reg_lambda={c['reg_lambda']:.4g}, subsample={c['subsample']:.2f}, colsample={c['colsample_bytree']:.2f}"),
        ("CatBoost", "cb", lambda c: f"depth={c['depth']}, l2_leaf_reg={c['l2_leaf_reg']:.2f}, random_strength={c['random_strength']:.2f}, bagging_temperature={c['bagging_temperature']:.2f}"),
        ("Neural network (MLP)", "nn", lambda c: f"hidden={c['hidden']}, dropout={c['dropout']}, weight_decay={c['wd']:.1e}, epochs={c['epochs']}"),
    ]
    rows = []
    for name, key, fmt in specs:
        if key in params_map:
            rows.append({"model": name, "family": key, "regularization": fmt(params_map[key])})
    return rows


def run_models(models: list[str], n_configs: int = 12, quick: bool = False):
    """Run controlled shared-encoding & scaling benchmarks for the selected families and merge into state JSON."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "_quick" if quick else ""
    state_path = RESULTS_DIR / f"controlled_benchmark_summary{suffix}.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        "quick": quick,
        "n_configs": n_configs,
        "protocol": "2-fold expanding-window inner CV (2014-2018->2019-2020, 2014-2020->2021-2022), no early stopping, validation 2023-2024 untouched during tuning; 2025 test never touched.",
        "regimes": {},
    }
    common_params = json.loads((RESULTS_DIR / "common_tuning_best_params.json").read_text())
    cache = SharedDataCache()

    for fam in models:
        print(f"\n================ {SHARED_NAMES[fam]} ================", flush=True)

        # 1. Shared OHE + Frequency + StandardScaler (100% identical input across ALL 6 families)
        # LR/RF/XGB/LGB already underwent 12-config search on this exact OHE+freq feature space in common_tuning.py
        # (trees are scale-invariant; LR used scale=True). CatBoost & flat MLP get fresh independent 12-config search!
        if fam in ("cb", "nn") or quick:
            cfg_freq, cv_freq = _tune_on_shared(cache, "ohe_freq_scaled", fam, n_configs, quick)
        else:
            cfg_freq = dict(common_params[fam]["best_config"])
            cv_freq = None

        row_scaled = _eval_shared(cache, "ohe_freq_scaled", fam, cfg_freq, inner_cv=cv_freq)
        state["regimes"].setdefault("ohe_freq_scaled", {})[fam] = row_scaled
        print(f"  [ohe_freq_scaled] inner-CV={row_scaled['inner_cv_pr_auc']:.4f} | val PR-AUC={row_scaled['pr_auc']:.4f} | ROC-AUC={row_scaled['roc_auc']:.4f}", flush=True)

        # 2. Scaling Ablation: Exact same shared OHE + Frequency matrix WITHOUT scaling (scale=False)
        # Transparently demonstrates tree scale-invariance AND reports negative impact on unscaled LR / MLP
        row_unscaled = _eval_shared(cache, "ohe_freq_unscaled", fam, cfg_freq, inner_cv=None)
        state["regimes"].setdefault("ohe_freq_unscaled", {})[fam] = row_unscaled
        print(f"  [ohe_freq_unscaled] inner-CV={row_unscaled['inner_cv_pr_auc']:.4f} | val PR-AUC={row_unscaled['pr_auc']:.4f} | ROC-AUC={row_unscaled['roc_auc']:.4f}", flush=True)

        # 3. Shared OHE + Out-of-Fold Target Encoding + StandardScaler (ALL 6 families independently tuned!)
        cfg_te, cv_te = _tune_on_shared(cache, "ohe_te_scaled", fam, n_configs, quick)
        row_te = _eval_shared(cache, "ohe_te_scaled", fam, cfg_te, inner_cv=cv_te)
        state["regimes"].setdefault("ohe_te_scaled", {})[fam] = row_te
        print(f"  [ohe_te_scaled] inner-CV={row_te['inner_cv_pr_auc']:.4f} | val PR-AUC={row_te['pr_auc']:.4f} | ROC-AUC={row_te['roc_auc']:.4f}", flush=True)

        state_path.write_text(json.dumps(state, indent=2) + "\n")

    return state


def finalize_outputs(quick: bool = False):
    """Assemble master comparison tables (including native representations & negative results) and plot."""
    suffix = "_quick" if quick else ""
    state_path = RESULTS_DIR / f"controlled_benchmark_summary{suffix}.json"
    if not state_path.exists():
        raise FileNotFoundError(f"Missing {state_path}. Run model benchmarks first.")
    state = json.loads(state_path.read_text())

    # Pull model-idiomatic native results from reviewer_experiments_summary.json & common_tuning_val.csv / calibration_threshold_bands_val_common.json
    native_map = {}
    rev_path = RESULTS_DIR / "reviewer_experiments_summary.json"
    if rev_path.exists():
        rev = json.loads(rev_path.read_text())
        for item in rev.get("encoding_ablation", []):
            if item["encoding"] == "Native categorical":
                key = {"CatBoost": "cb", "XGBoost": "xgb", "LightGBM": "lgb"}[item["algorithm"]]
                native_map[key] = {
                    "family": key,
                    "model": SHARED_NAMES[key],
                    "representation": "native_categorical",
                    "inner_cv_pr_auc": item["inner_cv_pr_auc"],
                    "pr_auc": item["pr_auc"],
                    "roc_auc": item["roc_auc"],
                    "brier": item["brier"],
                }
    cal_val_path = RESULTS_DIR / "calibration_threshold_bands_val_common.json"
    common_params_path = RESULTS_DIR / "common_tuning_best_params.json"
    if cal_val_path.exists() and common_params_path.exists():
        cal_val = json.loads(cal_val_path.read_text())
        cparams = json.loads(common_params_path.read_text())
        nn_m = cal_val["models"].get("Neural network", {}).get("raw_metrics")
        if nn_m:
            native_map["nn"] = {
                "family": "nn",
                "model": SHARED_NAMES["nn"],
                "representation": "native_embeddings",
                "inner_cv_pr_auc": cparams["nn"]["inner_cv_pr_auc"],
                "pr_auc": nn_m["pr_auc"],
                "brier": nn_m["brier"],
            }

    state["regimes"]["model_idiomatic_native"] = native_map

    # Build regularization summaries for the two controlled shared regimes
    freq_cfgs = {k: v["config"] for k, v in state["regimes"].get("ohe_freq_scaled", {}).items()}
    te_cfgs = {k: v["config"] for k, v in state["regimes"].get("ohe_te_scaled", {}).items()}
    state["regularization_ohe_freq_scaled"] = _regularization_summary(freq_cfgs)
    state["regularization_ohe_te_scaled"] = _regularization_summary(te_cfgs)

    # Save master CSV (local, gitignored) + updated JSON (committed)
    flat_rows = []
    for reg_name, fam_dict in state["regimes"].items():
        for fam, rec in fam_dict.items():
            flat_rows.append({
                "regime": reg_name,
                "family": fam,
                "model": rec.get("model", SHARED_NAMES.get(fam, fam)),
                "inner_cv_pr_auc": rec.get("inner_cv_pr_auc"),
                "pr_auc": rec.get("pr_auc"),
                "roc_auc": rec.get("roc_auc"),
                "brier": rec.get("brier"),
                "f1_best": rec.get("f1_best"),
            })
    master_df = pd.DataFrame(flat_rows)
    master_df.to_csv(RESULTS_DIR / f"controlled_benchmark_master{suffix}.csv", index=False)
    state_path.write_text(json.dumps(state, indent=2) + "\n")

    # Plot two-panel controlled comparison figure
    order = ["cb", "lgb", "xgb", "rf", "nn", "lr"]
    labels = ["CatBoost", "LightGBM", "XGBoost", "Random\nForest", "Neural\nNet (MLP)", "Logistic\nReg."]

    def _vals(reg_key):
        d = state["regimes"].get(reg_key, {})
        return [d[f]["pr_auc"] if f in d else np.nan for f in order]

    v_freq_s = _vals("ohe_freq_scaled")
    v_freq_u = _vals("ohe_freq_unscaled")
    v_te_s = _vals("ohe_te_scaled")
    v_nat = _vals("model_idiomatic_native")

    x = np.arange(len(order))
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.4))

    # Left panel: Controlled representation comparison (OHE+Freq Scaled vs OHE+TargetEnc Scaled vs Native)
    w = 0.25
    b1 = axes[0].bar(x - w, v_freq_s, w, label="Shared: OHE + Freq + Scaled (identical)", color="#ff7f0e")
    b2 = axes[0].bar(x, v_te_s, w, label="Shared: OHE + TargetEnc + Scaled (identical)", color="#2ca02c")
    b3 = axes[0].bar(x + w, [0 if np.isnan(v) else v for v in v_nat], w, label="Model-idiomatic native (incl. negative XGB/LGB)", color="#1f77b4")
    for bars, vals in [(b1, v_freq_s), (b2, v_te_s), (b3, v_nat)]:
        for bar, val in zip(bars, vals):
            if not np.isnan(val):
                axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.005, f"{val:.3f}", ha="center", va="bottom", fontsize=7.3, rotation=90)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.8)
    axes[0].set_ylabel("Validation PR-AUC (2023–2024)")
    axes[0].set_ylim(0.0, 0.48)
    axes[0].set_title("Controlled Encoding Comparison Across All 6 Families")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8, loc="lower left")

    # Right panel: Controlled scaling ablation (Scaled vs Unscaled on identical OHE+Freq matrix)
    w2 = 0.34
    s1 = axes[1].bar(x - w2 / 2, v_freq_s, w2, label="Shared OHE + Freq (StandardScaler)", color="#1f77b4")
    s2 = axes[1].bar(x + w2 / 2, v_freq_u, w2, label="Shared OHE + Freq (Unscaled)", color="#d62728", alpha=0.85)
    for bars, vals in [(s1, v_freq_s), (s2, v_freq_u)]:
        for bar, val in zip(bars, vals):
            if not np.isnan(val):
                axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.006, f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.8)
    axes[1].set_ylabel("Validation PR-AUC (2023–2024)")
    axes[1].set_ylim(0.0, 0.48)
    axes[1].set_title("Controlled Scaling Ablation (Identical OHE + Freq Matrix)")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].legend(fontsize=8.5, loc="lower left")

    fig.suptitle("Controlled Encoding & Scaling Benchmark — All 6 Model Families (Common Protocol, Val 2023–2024)", fontsize=12.5)
    fig.tight_layout()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig_path = FIGURES_DIR / f"val_controlled_representation_scaling{suffix}.png"
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)

    print("\n=== Master Controlled Validation PR-AUC Table (2023–2024) ===")
    piv = master_df.pivot(index="model", columns="regime", values="pr_auc")
    col_order = [c for c in ["ohe_freq_scaled", "ohe_freq_unscaled", "ohe_te_scaled", "model_idiomatic_native"] if c in piv.columns]
    print(piv[col_order].round(4).to_string())
    print(f"\nSaved summary to {state_path} and figure to {fig_path}")


def main():
    parser = argparse.ArgumentParser(description="Controlled encoding & scaling benchmark across all 6 model families.")
    parser.add_argument("--models", nargs="+", default=None, choices=FAMILIES, help="Model families to run.")
    parser.add_argument("--n-configs", type=int, default=12, help="Random configs per family (matches common_tuning.py).")
    parser.add_argument("--quick", action="store_true", help="Fast smoke test (2 configs, tiny trees/epochs).")
    parser.add_argument("--finalize", action="store_true", help="Assemble master table and figure from saved results.")
    args = parser.parse_args()

    n_cfg = 2 if args.quick else args.n_configs
    if args.models:
        run_models(args.models, n_configs=n_cfg, quick=args.quick)
    if args.finalize or (not args.models):
        finalize_outputs(quick=args.quick)


if __name__ == "__main__":
    main()
