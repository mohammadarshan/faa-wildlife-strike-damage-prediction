"""One tuning protocol for every model family (the professor's "consistent tuning" request).

Run from the repo root:
    python -m src.common_tuning --quick                  # 2 configs per family, tiny models: checks that it runs
    python -m src.common_tuning                          # all six families, 12 configurations each (about 1.5-2 hours)
    python -m src.common_tuning --models lr rf           # only these families (the others stay as they are in the files)
    python -m src.common_tuning --n-configs 8            # a smaller budget, the SAME for every family
    python -m src.common_tuning --final-only --include-test   # LATER: refit the saved best configs and also predict 2025
    python -m src.common_tuning --final-only --drop-wildlife  # pre-impact comparison: same configs, no SPECIES / SIZE columns

The protocol (identical for logistic regression, random forest, XGBoost, LightGBM, CatBoost and the network)
  1. TUNING uses the training years only, with two expanding-window folds:
         fold A: fit 2014-2018, score 2019-2020      fold B: fit 2014-2020, score 2021-2022
     A configuration's score is its mean PR-AUC over the two folds.
  2. The search is RANDOM with the same number of configurations for every family and a fixed seed.
  3. NO early stopping anywhere and nothing is scored on 2023-2024 during tuning. The number of trees (boosting) and
     the number of epochs (network) are tuned settings like any other.
  4. The best configuration of each family is refitted on 2014-2022 and scored on 2023-2024, which no tuning step
     has seen. That is the comparison set for the final report.
  5. 2025 (the test year) and the partial year 2026 are only predicted when --include-test / --include-forward is
     given. 2025 was already scored once on Nov 30 with the earlier models, so a new look at it must be disclosed.

Outputs (reports/results/): common_tuning_trials.csv, common_tuning_best_params.json, common_tuning_val.csv and
predictions_validation_common.csv (same layout as predictions_validation.csv). With --quick the names end in _quick.
"""
import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.baselines import OneFeatureRateBaseline
from src.classical_tuning import fit_lr, fit_rf
from src.data_loading import ROOT, load_raw, make_target, split_features
from src.evaluation import evaluate_predictions, sanitize_feature_names
from src.preprocessing import BINARY, HIGH_CARD, LOW_CARD, NUMERIC, add_features, build_preprocessor

RESULTS_DIR = ROOT / "reports" / "results"
SEED = 42
FAMILIES = ["lr", "rf", "xgb", "lgb", "cb", "nn"]
NAMES = {"lr": "Logistic regression", "rf": "Random forest", "xgb": "XGBoost", "lgb": "LightGBM",
         "cb": "CatBoost (native)", "nn": "Neural network"}
FOLDS = {"A": ((2014, 2018), (2019, 2020)), "B": ((2014, 2020), (2021, 2022))}
FINAL = {"train": (2014, 2022), "validation": (2023, 2024), "test": (2025, 2025), "forward2026": (2026, 2026)}
META_COLS = ["INCIDENT_YEAR", "SIZE", "PHASE_OF_FLIGHT", "FAAREGION", "STATE", "AC_MASS", "SPECIES"]


# ----------------------------------------------------------------------------------------------
# Search spaces: random search, the same number of draws for every family
# ----------------------------------------------------------------------------------------------
def _loguni(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def _pick(rng, options):
    return options[int(rng.integers(len(options)))]


def sample_config(family, rng, quick=False):
    n_trees = [20] if quick else [200, 400, 700, 1000]
    if family == "lr":
        return dict(C=_loguni(rng, 0.003, 1.0), l1_ratio=float(rng.uniform(0.05, 0.95)))
    if family == "rf":
        return dict(min_samples_leaf=int(_pick(rng, [2, 3, 5, 10, 20, 40])), max_features=_pick(rng, ["sqrt", 0.1, 0.2, 0.35]),
                    n_estimators=50 if quick else 300)
    if family == "xgb":
        return dict(n_estimators=int(_pick(rng, n_trees)), max_depth=int(rng.integers(3, 10)), learning_rate=_loguni(rng, 0.01, 0.2),
                    subsample=float(rng.uniform(0.6, 1.0)), colsample_bytree=float(rng.uniform(0.5, 1.0)),
                    min_child_weight=_loguni(rng, 1.0, 20.0), reg_alpha=_loguni(rng, 1e-6, 10.0),
                    reg_lambda=_loguni(rng, 1e-6, 10.0), gamma=float(rng.uniform(0.0, 5.0)))
    if family == "lgb":
        return dict(n_estimators=int(_pick(rng, n_trees)), num_leaves=int(rng.integers(15, 128)), max_depth=int(_pick(rng, [6, 8, 10, -1])),
                    learning_rate=_loguni(rng, 0.01, 0.2), subsample=float(rng.uniform(0.6, 1.0)),
                    colsample_bytree=float(rng.uniform(0.5, 1.0)), min_child_samples=int(rng.integers(10, 101)),
                    reg_alpha=_loguni(rng, 1e-6, 10.0), reg_lambda=_loguni(rng, 1e-6, 10.0))
    if family == "cb":
        return dict(iterations=int(_pick(rng, [20] if quick else [200, 400, 600, 800])), depth=int(rng.integers(4, 9)),
                    learning_rate=_loguni(rng, 0.02, 0.2), l2_leaf_reg=_loguni(rng, 1.0, 10.0),
                    random_strength=float(rng.uniform(0.0, 5.0)), bagging_temperature=float(rng.uniform(0.0, 3.0)),
                    border_count=int(_pick(rng, [64, 128, 254])))
    if family == "nn":
        return dict(hidden=list(_pick(rng, [(128, 64), (256, 128), (512, 256), (256, 128, 64)])), dropout=float(_pick(rng, [0.2, 0.3, 0.4])),
                    emb_dropout=0.1, lr=_loguni(rng, 3e-4, 3e-3), wd=float(_pick(rng, [1e-6, 1e-5, 1e-4])),
                    batch=int(_pick(rng, [512, 1024])), epochs=2 if quick else int(_pick(rng, [6, 10, 15])))
    raise ValueError(family)


# ----------------------------------------------------------------------------------------------
# Data: features are built once; each fold fits its own encoders on its own training years
# ----------------------------------------------------------------------------------------------
def catboost_frame(X):
    cat_cols = LOW_CARD + HIGH_CARD
    F = X[NUMERIC + cat_cols + BINARY].copy()
    for col in cat_cols:
        F[col] = F[col].astype(object).where(F[col].notna(), "(blank)").astype(str)
    return F, cat_cols


class Runner:
    def __init__(self, include_test=False, include_forward=False, drop_wildlife=False):
        if drop_wildlife:
            # Pre-impact feature set: the species and size columns (and the flag built from SPECIES) are taken out of the
            # shared feature lists, in place, before any matrix is built. Run this mode in its own process.
            for lst, col in ((HIGH_CARD, "SPECIES"), (LOW_CARD, "SIZE"), (BINARY, "species_unknown")):
                if col in lst:
                    lst.remove(col)
            if "src.neural" in sys.modules:
                sys.modules["src.neural"].CAT_COLS[:] = LOW_CARD + HIGH_CARD
        self.df = load_raw()
        self.df["target"] = make_target(self.df)
        X, y, _ = split_features(self.df)
        self.X = add_features(X)
        self.y = np.asarray(y, dtype=int)
        self.year = pd.to_numeric(self.df["INCIDENT_YEAR"], errors="coerce").to_numpy()
        self.cb_frame, self.cat_cols = catboost_frame(self.X)
        self.final_sets = ["validation"] + (["test"] if include_test else []) + (["forward2026"] if include_forward else [])
        self.cache = {}

    def mask(self, span):
        return (self.year >= span[0]) & (self.year <= span[1])

    def context(self, ctx):
        """(train mask, [evaluation masks]) for fold 'A', fold 'B' or the 'final' fit."""
        if ctx in FOLDS:
            tr, ev = FOLDS[ctx]
            return self.mask(tr), [self.mask(ev)]
        return self.mask(FINAL["train"]), [self.mask(FINAL[s]) for s in self.final_sets]

    def data(self, kind, ctx):
        key = (kind, ctx)
        if key in self.cache:
            return self.cache[key]
        tr, evs = self.context(ctx)
        out = dict(ytr=self.y[tr], yev=[self.y[m] for m in evs])
        if kind in ("lr", "tree"):
            pre = build_preprocessor(add_missing_indicators=True, scale=(kind == "lr"))
            pre.fit(self.X.loc[tr])
            Xtr, Xev = pre.transform(self.X.loc[tr]), [pre.transform(self.X.loc[m]) for m in evs]
            if kind == "tree":
                Xtr, Xev = sanitize_feature_names(Xtr), [sanitize_feature_names(x) for x in Xev]
            out.update(Xtr=Xtr, Xev=Xev)
        elif kind == "cb":
            out.update(Xtr=self.cb_frame.loc[tr], Xev=[self.cb_frame.loc[m] for m in evs])
        elif kind == "nn":
            from src.neural import NNEncoder
            enc = NNEncoder(add_missing_indicators=True).fit(self.X.loc[tr])
            out.update(enc=enc, Xtr=enc.transform(self.X.loc[tr]), Xev=[enc.transform(self.X.loc[m]) for m in evs])
        self.cache[key] = out
        return out


# ----------------------------------------------------------------------------------------------
# Fit one configuration and predict every evaluation set (no early stopping anywhere)
# ----------------------------------------------------------------------------------------------
def fit_predict(family, cfg, d):
    Xtr, ytr, Xev = d["Xtr"], d["ytr"], d["Xev"]
    if family == "lr":
        model, p, _, _ = fit_lr(Xtr, ytr, Xev[0], cfg["C"], cfg["l1_ratio"])
        return [p] + [model.predict_proba(x)[:, 1] for x in Xev[1:]]
    if family == "rf":
        model, p, _ = fit_rf(Xtr, ytr, Xev[0], cfg["min_samples_leaf"], cfg["max_features"], cfg["n_estimators"])
        return [p] + [model.predict_proba(x)[:, 1] for x in Xev[1:]]
    if family == "xgb":
        import xgboost as xgb
        model = xgb.XGBClassifier(tree_method="hist", eval_metric="aucpr", random_state=SEED, n_jobs=-1, **cfg)
        model.fit(Xtr, ytr, verbose=False)
    elif family == "lgb":
        import lightgbm as lgb
        model = lgb.LGBMClassifier(subsample_freq=1, random_state=SEED, n_jobs=-1, verbose=-1, **cfg)
        model.fit(Xtr, ytr)
    elif family == "cb":
        from catboost import CatBoostClassifier
        model = CatBoostClassifier(eval_metric="Logloss", random_seed=SEED, allow_writing_files=False, verbose=False,
                                   thread_count=-1, **cfg)
        model.fit(Xtr, ytr, cat_features=LOW_CARD + HIGH_CARD)
    elif family == "nn":
        return fit_nn(d, cfg)
    else:
        raise ValueError(family)
    return [model.predict_proba(x)[:, 1] for x in Xev]


def fit_nn(d, cfg):
    import torch
    from torch import nn
    from src.neural import TabularMLP, predict
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    (Xc_tr, Xn_tr), ytr, enc = d["Xtr"], d["ytr"], d["enc"]
    model = TabularMLP(enc.cardinalities_, Xn_tr.shape[1], tuple(cfg["hidden"]), cfg["dropout"], cfg["emb_dropout"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    loss_fn = nn.BCEWithLogitsLoss()
    xc = torch.as_tensor(np.array(Xc_tr), dtype=torch.long)
    xn = torch.as_tensor(np.array(Xn_tr), dtype=torch.float32)
    yt = torch.as_tensor(np.array(ytr), dtype=torch.float32)
    n, bs = len(yt), cfg["batch"]
    for _ in range(cfg["epochs"]):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            loss_fn(model(xc[idx], xn[idx]), yt[idx]).backward()
            opt.step()
    return [predict(model, Xc, Xn) for Xc, Xn in d["Xev"]]


KIND = {"lr": "lr", "rf": "tree", "xgb": "tree", "lgb": "tree", "cb": "cb", "nn": "nn"}


def search(runner, family, n_configs, quick):
    rng = np.random.default_rng(SEED + FAMILIES.index(family) + 1)
    rows = []
    for i in range(n_configs):
        cfg = sample_config(family, rng, quick)
        t0 = time.perf_counter()
        scores = {}
        for fold in FOLDS:
            d = runner.data(KIND[family], fold)
            p = fit_predict(family, cfg, d)[0]
            scores[fold] = float(average_precision_score(d["yev"][0], p))
        mean = float(np.mean(list(scores.values())))
        rows.append(dict(family=family, config_id=i, config=json.dumps(cfg), fold_A=scores["A"], fold_B=scores["B"],
                         mean_pr_auc=mean, seconds=round(time.perf_counter() - t0, 1)))
        print(f"  [{family}] config {i + 1}/{n_configs}: fold A {scores['A']:.4f}, fold B {scores['B']:.4f}, "
              f"mean {mean:.4f} ({rows[-1]['seconds']:.0f}s)")
    best = max(rows, key=lambda r: r["mean_pr_auc"])
    return rows, json.loads(best["config"]), best["mean_pr_auc"]


def meta_frame(runner, span):
    m = runner.mask(span)
    frame = runner.df.loc[m, META_COLS].copy()
    frame.insert(0, "y", runner.y[m])
    frame.index.name = "row_id"
    return frame


def save_predictions(path, meta, probs):
    frame = pd.read_csv(path, index_col="row_id") if path.exists() else None
    if frame is None or len(frame) != len(meta):
        frame = meta.copy()
    for family, p in probs.items():
        frame[f"prob_{family}"] = np.asarray(p, dtype=float)
    frame.to_csv(path)


def run(models=FAMILIES, n_configs=12, quick=False, include_test=False, include_forward=False, final_only=False, drop_wildlife=False, reuse_full_params=False):
    suffix = "_quick" if quick else ""
    psuf = "_preimpact" if drop_wildlife else ""
    if reuse_full_params and not (drop_wildlife and final_only):
        raise SystemExit("--reuse-full-params only applies with --drop-wildlife --final-only.")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    runner = Runner(include_test, include_forward, drop_wildlife)
    print(f"Protocol: folds A {FOLDS['A']} and B {FOLDS['B']}; {n_configs} random configurations per family; "
          f"no early stopping; validation {FINAL['validation']} is not used in tuning (drop_wildlife={drop_wildlife}).")
    trials_path = RESULTS_DIR / f"common_tuning_trials{psuf}{suffix}.csv"
    params_path = RESULTS_DIR / (
        f"common_tuning_best_params{suffix}.json"
        if reuse_full_params
        else f"common_tuning_best_params{psuf}{suffix}.json"
    )
    trials = pd.read_csv(trials_path) if trials_path.exists() else pd.DataFrame()
    params = json.loads(params_path.read_text()) if params_path.exists() else {}
    val_rows, preds = [], {s: {} for s in runner.final_sets}
    for family in models:
        print(f"\n=== {NAMES[family]} ===", flush=True)
        if final_only:
            if family not in params:
                raise SystemExit(f"No saved configuration for {family} in {params_path.name}. Run the search first.")
            best_cfg, best_cv, rows = params[family]["best_config"], params[family]["inner_cv_pr_auc"], None
            print(f"  using the saved best configuration (no search): {best_cfg}", flush=True)
        else:
            rows, best_cfg, best_cv = search(runner, family, n_configs, quick)
        d = runner.data(KIND[family], "final")
        t0 = time.perf_counter()
        probs = fit_predict(family, best_cfg, d)
        secs = time.perf_counter() - t0
        for s, p in zip(runner.final_sets, probs):
            preds[s][family] = p
        val_rows.append(evaluate_predictions(d["yev"][0], probs[0], NAMES[family], train_seconds=secs))
        val_rows[-1]["inner_cv_pr_auc"] = best_cv
        print(f"  best config {best_cfg}\n  inner-CV PR-AUC {best_cv:.4f} -> validation PR-AUC {val_rows[-1]['pr_auc']:.4f}", flush=True)
        if rows is not None:                                        # a search was run: record it (saved after every family)
            if len(trials):
                trials = trials[trials["family"] != family]
            trials = pd.concat([trials, pd.DataFrame(rows)], ignore_index=True)
            params[family] = dict(best_config=best_cfg, inner_cv_pr_auc=best_cv, n_configs=n_configs)
            trials.to_csv(trials_path, index=False)
            params_path.write_text(json.dumps(params, indent=2) + "\n")
        for s in runner.final_sets:
            name = {"validation": "validation", "test": "test", "forward2026": "forward2026"}[s]
            save_predictions(RESULTS_DIR / f"predictions_{name}_common{psuf}{suffix}.csv", meta_frame(runner, FINAL[s]), {family: preds[s][family]})

    # Also score the deterministic Species-size baseline on the exact same train -> eval splits (Reviewer Comment 5)
    if not drop_wildlife:
        tr_mask, ev_masks = runner.context("final")
        t0 = time.perf_counter()
        size_rule = OneFeatureRateBaseline(column="SIZE").fit(runner.X.loc[tr_mask], runner.y[tr_mask])
        size_secs = time.perf_counter() - t0
        size_probs = [size_rule.predict_proba(runner.X.loc[m]) for m in ev_masks]
        val_rows.append(evaluate_predictions(runner.y[ev_masks[0]], size_probs[0], "Species-size rule (baseline)", train_seconds=size_secs))
        val_rows[-1]["inner_cv_pr_auc"] = np.nan
        for s, p in zip(runner.final_sets, size_probs):
            name = {"validation": "validation", "test": "test", "forward2026": "forward2026"}[s]
            save_predictions(RESULTS_DIR / f"predictions_{name}_common{psuf}{suffix}.csv", meta_frame(runner, FINAL[s]), {"size": p})

    val_df = pd.DataFrame(rows_to_df := val_rows)
    old = RESULTS_DIR / f"common_tuning_val{psuf}{suffix}.csv"
    if old.exists():
        prev = pd.read_csv(old)
        val_df = pd.concat([prev[~prev.model.isin(val_df.model)], val_df], ignore_index=True)
    val_df.to_csv(old, index=False)
    return val_df, params


def main():
    parser = argparse.ArgumentParser(description="One tuning protocol for every model family.")
    parser.add_argument("--models", nargs="+", default=FAMILIES, choices=FAMILIES)
    parser.add_argument("--n-configs", type=int, default=12, help="Random configurations per family (the same for all).")
    parser.add_argument("--quick", action="store_true", help="2 configurations per family and tiny models.")
    parser.add_argument("--include-test", action="store_true", help="Also predict 2025 with the final models (disclose it).")
    parser.add_argument("--include-forward", action="store_true", help="Also predict the partial year 2026.")
    parser.add_argument("--drop-wildlife", action="store_true",
                        help="Pre-impact feature set (no SPECIES, SIZE, species_unknown); supports independent tuning or --final-only.")
    parser.add_argument("--reuse-full-params", action="store_true",
                        help="With --drop-wildlife --final-only, reuse full-feature best params instead of pre-impact tuned params.")
    parser.add_argument("--final-only", action="store_true",
                        help="Skip the search: refit the saved best configurations and predict (use with --include-test later).")
    args = parser.parse_args()
    val_df, params = run(args.models, 2 if args.quick else args.n_configs, args.quick, args.include_test, args.include_forward, args.final_only, args.drop_wildlife, args.reuse_full_params)
    print("\n=== Validation 2023-2024 (never used in tuning), best configuration per family ===")
    cols = ["model", "inner_cv_pr_auc", "pr_auc", "roc_auc", "brier", "recall_at_p20", "recall_at_p50", "f1_best", "train_seconds"]
    print(val_df[cols].round(4).sort_values("pr_auc", ascending=False).to_string(index=False))
    print(f"\nSaved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()