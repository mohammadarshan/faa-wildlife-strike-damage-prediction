"""Grouped SHAP and permutation importance for the CatBoost model (native categoricals), overall and by slice (RQ2).

Run from the repo root:
    python -m src.shap_groups --quick      # 2,000-strike SHAP sample, 2 permutation repeats: checks that it runs
    python -m src.shap_groups              # 10,000-strike SHAP sample, 5 permutation repeats

Single columns are a poor unit for the question "which factors drive damage risk": the aircraft is described by a
dozen related columns (type, manufacturer, engine, class, operator...), and shuffling one of them barely hurts
because the others fill in. So the 31 model features are put into six groups:
  Wildlife              SPECIES, SIZE, WARNED, species_unknown
  Aircraft and operator OPID, AIRCRAFT, AMA, AMO, EMA, EMO, AC_CLASS, AC_MASS, TYPE_ENG, NUM_ENGS, ENG_1_POS, ENG_2_POS
  Flight                PHASE_OF_FLIGHT, HEIGHT, SPEED, DISTANCE
  Weather               SKY, PRECIPITATION
  Location              AIRPORT_ID, RUNWAY, STATE, FAAREGION, LATITUDE, LONGITUDE
  Time                  INCIDENT_MONTH, TIME_HOUR, TIME_OF_DAY
Two measures per group, both on the validation years (2023-2024); the test year is never touched:
  SHAP share        the group's share of the average absolute SHAP value (SHAP values of a group's columns are
                    summed for each strike first, so a group is not penalized for being split into many columns)
  permutation drop  PR-AUC lost when all of a group's columns are shuffled together (same row order for all)
SHAP is also computed within slices (phase of flight, species size) to show whether the drivers differ.
"""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.data_loading import ROOT

RESULTS_DIR = ROOT / "reports" / "results"
FIGURES_DIR = ROOT / "reports" / "figures"
SEED = 42
GROUPS = {
    "Wildlife": ["SPECIES", "SIZE", "WARNED", "species_unknown"],
    "Aircraft and operator": ["OPID", "AIRCRAFT", "AMA", "AMO", "EMA", "EMO", "AC_CLASS", "AC_MASS", "TYPE_ENG",
                              "NUM_ENGS", "ENG_1_POS", "ENG_2_POS"],
    "Flight": ["PHASE_OF_FLIGHT", "HEIGHT", "SPEED", "DISTANCE"],
    "Weather": ["SKY", "PRECIPITATION"],
    "Location": ["AIRPORT_ID", "RUNWAY", "STATE", "FAAREGION", "LATITUDE", "LONGITUDE"],
    "Time": ["INCIDENT_MONTH", "TIME_HOUR", "TIME_OF_DAY"],
}
SLICE_VARS = {"Phase of flight": "PHASE_OF_FLIGHT", "Species size": "SIZE"}
MIN_SLICE_N = 150   # strikes in the SHAP sample


def group_shap(shap_vals, columns):
    """Per-strike SHAP summed within each group -> DataFrame (strikes x groups). Fails if a column has no group."""
    cols = list(columns)
    grouped = {c for g in GROUPS.values() for c in g}
    missing = [c for c in cols if c not in grouped]
    if missing:
        raise ValueError(f"Features without a group: {missing}. Add them to GROUPS in shap_groups.py.")
    sv = pd.DataFrame(np.asarray(shap_vals), columns=cols)
    return pd.DataFrame({g: sv[[c for c in members if c in sv.columns]].sum(axis=1) for g, members in GROUPS.items()})


def group_importance(gs):
    """Mean absolute grouped SHAP and each group's share of the total."""
    mean_abs = gs.abs().mean()
    return pd.DataFrame({"mean_abs_shap": mean_abs, "share": mean_abs / mean_abs.sum()})


def by_slice(gs, labels_by_var, min_n=MIN_SLICE_N):
    rows = []
    for var, labels in labels_by_var.items():
        for value in sorted(labels.unique()):
            mask = (labels == value).to_numpy()
            if mask.sum() < min_n:
                continue
            imp = group_importance(gs[mask])
            for g in imp.index:
                rows.append(dict(slice_var=var, slice=value, n=int(mask.sum()), group=g,
                                 mean_abs_shap=float(imp.loc[g, "mean_abs_shap"]), share=float(imp.loc[g, "share"])))
    return pd.DataFrame(rows)


def group_permutation(model, X, y, repeats, seed):
    rng = np.random.default_rng(seed)
    base = float(average_precision_score(y, model.predict_proba(X)[:, 1]))
    rows = []
    for g, members in GROUPS.items():
        cols = [c for c in members if c in X.columns]
        drops = []
        for _ in range(repeats):
            perm = rng.permutation(len(X))
            Xp = X.copy()
            for c in cols:                                  # the same row order for every column of the group
                Xp[c] = X[c].to_numpy()[perm]
            drops.append(base - float(average_precision_score(y, model.predict_proba(Xp)[:, 1])))
        d = np.asarray(drops)
        rows.append(dict(group=g, pr_auc_drop=float(d.mean()), pr_auc_drop_std=float(d.std(ddof=1)) if repeats > 1 else 0.0))
        print(f"  {g}: PR-AUC drop {d.mean():.4f}")
    return base, pd.DataFrame(rows)


def run(scheme="main", shap_sample=10000, repeats=5, save=True, source="common"):
    from catboost import Pool                               # imported here so the pure functions above need no CatBoost
    from src.boosting import _prepare_catboost_native
    from src.boosting_tuning import _make_catboost_model
    from src.explainability import _stratified_sample_indices, load_tuned_params

    (X_tr, y_tr), (X_va, y_va), cat_cols = _prepare_catboost_native(scheme)
    if source == "common":      # the configuration chosen by src.common_tuning; no early stopping
        from catboost import CatBoostClassifier
        cfg = json.loads((RESULTS_DIR / "common_tuning_best_params.json").read_text())["cb"]["best_config"]
        print("Fitting CatBoost with the common-protocol configuration, no early stopping (about 5 minutes) ...")
        model = CatBoostClassifier(eval_metric="Logloss", random_seed=SEED, allow_writing_files=False, verbose=False,
                                   thread_count=-1, **cfg)
        model.fit(X_tr, y_tr, cat_features=cat_cols)
    else:                       # the earlier configuration tuned and early-stopped on validation
        cfg = load_tuned_params()
        balanced = bool(cfg.get("balanced", False))
        cb = cfg["models"]["catboost"]
        print("Fitting the earlier tuned CatBoost model on train (about 5 minutes) ...")
        model = _make_catboost_model(cb["params"], balanced=balanced, iterations=int(cb["best_iteration"]) + 100, seed=SEED)
        model.fit(X_tr, y_tr, cat_features=cat_cols, eval_set=(X_va, y_va), use_best_model=True)

    idx = _stratified_sample_indices(y_va, shap_sample, SEED)
    X_sub, y_sub = X_va.iloc[idx], y_va[idx]
    print(f"SHAP on a stratified sample of {len(idx):,} validation strikes ({int(y_sub.sum())} damaging) ...")
    shap_vals = model.get_feature_importance(Pool(X_sub, y_sub, cat_features=cat_cols), type="ShapValues")[:, :-1]
    gs = group_shap(shap_vals, X_sub.columns)
    overall = group_importance(gs)

    print("Grouped permutation importance on all validation strikes ...")
    base_ap, perm = group_permutation(model, X_va, y_va, repeats, SEED)
    overall = overall.join(perm.set_index("group")).reset_index(names="group").sort_values("share", ascending=False)

    labels = {var: X_sub[col].reset_index(drop=True) for var, col in SLICE_VARS.items()}
    sliced = by_slice(gs.reset_index(drop=True), labels)

    if save:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        tag = "_common" if source == "common" else ""
        overall.to_csv(RESULTS_DIR / f"shap_groups_overall{tag}.csv", index=False)
        sliced.to_csv(RESULTS_DIR / f"shap_groups_by_slice{tag}.csv", index=False)
        plot(overall, sliced, base_ap, FIGURES_DIR / f"val_shap_groups{tag}.png")
    return overall, sliced, base_ap


def plot(overall, sliced, base_ap, path):
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw=dict(width_ratios=[1, 1, 1.5]))
    o = overall.sort_values("share")
    axes[0].barh(o["group"], o["share"] * 100, color="#1F3A5F")
    axes[0].set_xlabel("Share of mean |SHAP| (%)"); axes[0].set_title("SHAP importance by group", loc="left", fontsize=10)
    p = overall.sort_values("pr_auc_drop")
    axes[1].barh(p["group"], p["pr_auc_drop"], xerr=p["pr_auc_drop_std"], color="#C0504D", capsize=3)
    axes[1].set_xlabel(f"PR-AUC lost when the group is shuffled (from {base_ap:.3f})")
    axes[1].set_title("Permutation importance by group", loc="left", fontsize=10)
    if len(sliced):
        piv = sliced.assign(row=lambda d: d["slice_var"] + ": " + d["slice"] + " (n=" + d["n"].astype(str) + ")") \
                    .pivot_table(index="row", columns="group", values="share", sort=False)[list(GROUPS)]
        im = axes[2].imshow(piv.to_numpy() * 100, cmap="Blues", aspect="auto")
        axes[2].set_xticks(range(piv.shape[1])); axes[2].set_xticklabels(piv.columns, rotation=30, ha="right", fontsize=8)
        axes[2].set_yticks(range(piv.shape[0])); axes[2].set_yticklabels(piv.index, fontsize=8)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                axes[2].text(j, i, f"{piv.iloc[i, j] * 100:.0f}", ha="center", va="center", fontsize=8,
                             color="white" if piv.iloc[i, j] * 100 > 30 else "black")
        axes[2].set_title("Share of mean |SHAP| (%) within each slice", loc="left", fontsize=10)
        fig.colorbar(im, ax=axes[2], fraction=0.04)
    else:
        axes[2].axis("off")
    for ax in axes[:2]:
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("CatBoost (native categoricals): which groups of factors drive damage risk, validation 2023-2024", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Grouped SHAP and permutation importance, overall and by slice.")
    parser.add_argument("--scheme", default="main", choices=["main", "all_years", "random"])
    parser.add_argument("--shap-sample", type=int, default=10000)
    parser.add_argument("--perm-repeats", type=int, default=5)
    parser.add_argument("--quick", action="store_true", help="2,000-strike sample and 2 repeats.")
    parser.add_argument("--source", default="common", choices=["common", "earlier"],
                        help="common: configuration from src.common_tuning (default); earlier: the validation-tuned one.")
    args = parser.parse_args()
    t0 = time.perf_counter()
    overall, sliced, base_ap = run(args.scheme, 2000 if args.quick else args.shap_sample,
                                   2 if args.quick else args.perm_repeats, source=args.source)
    print(f"\n=== Groups of factors, validation (baseline PR-AUC {base_ap:.4f}) ===")
    print(overall.round(4).to_string(index=False))
    print("\n=== Share of mean |SHAP| (%) within slices ===")
    if len(sliced):
        piv = sliced.assign(row=lambda d: d["slice_var"] + ": " + d["slice"] + " (n=" + d["n"].astype(str) + ")") \
                    .pivot_table(index="row", columns="group", values="share", sort=False)[list(GROUPS)]
        print((piv * 100).round(1).to_string())
    print(f"\nSaved results to {RESULTS_DIR} and figures to {FIGURES_DIR} ({time.perf_counter() - t0:.0f}s)")


if __name__ == "__main__":
    main()