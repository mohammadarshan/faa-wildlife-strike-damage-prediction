"""Final evaluation on the 2025 TEST year: calibrated probabilities and cost-sensitive decisions.

THIS SCORES THE TEST YEAR. Run it once, after every modeling decision is final, and only after:
    python -m src.final_predictions --include-test
Then, from the repo root:
    python -m src.test_evaluation
    python -m src.test_evaluation --quick     # 100 resamples, a fast check

What it does
1. Calibration. The calibrators fitted on the validation years (src.calibration) are applied to the test
   probabilities. Nothing is refitted on test. It reports each model's raw and calibrated scores next to its
   validation scores, so the gap between the two periods is visible.
2. Cost-sensitive decisions (RQ3). For a cost ratio r (a missed damaging strike costs r times a false alarm),
   expected cost per strike = (r * missed + false alarms) / strikes. For each model and ratio r in 3..10 the
   threshold is chosen on the VALIDATION years and then applied, unchanged, to the test year:
     "validation-optimal"  the threshold that minimizes expected cost on validation (leave-one-year-out calibrated)
     "Bayes"               the textbook threshold 1 / (r + 1), which is optimal when probabilities are calibrated
   The saving is measured against the best policy that uses no model: alert on nothing (cost r x damage rate) or
   alert on everything (cost 1 - damage rate). Intervals are 95% bootstrap intervals over the test strikes
   (the thresholds stay fixed; only the strikes are resampled).
"""
import argparse

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.calibration import NAMES, metrics, plot_threshold_region_calibration, threshold_band_calibration
from src.data_loading import ROOT
import json

RESULTS_DIR = ROOT / "reports" / "results"
FIGURES_DIR = ROOT / "reports" / "figures"
RATIOS = [3, 4, 5, 6, 7, 8, 9, 10]
GRID = np.linspace(0.005, 0.95, 500)
SEED = 42
POLICIES = ["validation-optimal", "Bayes"]


def load_calibrators(path):
    """Load calibrators.joblib. A file saved while src/calibration.py ran as a script stores its classes under the
    name '__main__', so those names are made available here first; files saved by the fixed script load directly."""
    import __main__
    from src.calibration import CALIBRATORS
    for cls in CALIBRATORS.values():
        if not hasattr(__main__, cls.__name__):
            setattr(__main__, cls.__name__, cls)
    return joblib.load(path)


def cost_curve(y, p, r, grid=GRID):
    """Expected cost per strike for every threshold in the grid (a strike is alerted when p >= threshold)."""
    y = np.asarray(y, dtype=int)
    order = np.argsort(-p)
    ps, ys = p[order], y[order]
    ctp, cfp = np.cumsum(ys), np.cumsum(1 - ys)
    k = np.searchsorted(-ps, -grid, side="right")
    tp = np.where(k > 0, ctp[np.clip(k - 1, 0, len(y) - 1)], 0)
    fp = np.where(k > 0, cfp[np.clip(k - 1, 0, len(y) - 1)], 0)
    return (r * (y.sum() - tp) + fp) / len(y)


def policy_stats(y, alert, r):
    y = np.asarray(y, dtype=int)
    tp = int((alert & (y == 1)).sum()); fp = int((alert & (y == 0)).sum()); fn = int((~alert & (y == 1)).sum())
    n = len(y)
    prevalence = y.mean()
    cost = (r * fn + fp) / n
    naive = min(r * prevalence, 1 - prevalence)
    return dict(expected_cost=cost, never_alert_cost=r * prevalence, always_alert_cost=1 - prevalence,
                savings_pct=100 * (naive - cost) / naive,
                precision=tp / (tp + fp) if tp + fp else 0.0, recall=tp / (tp + fn) if tp + fn else 0.0,
                alert_rate=(tp + fp) / n, tp=tp, fp=fp, fn=fn)


def run(boot=1000, save=True, tag="", eval_split="test"):
    prefix = "test" if eval_split == "test" else eval_split
    vpath, tpath = RESULTS_DIR / f"predictions_validation_calibrated{tag}.csv", RESULTS_DIR / f"predictions_{eval_split}{tag}.csv"
    for path, hint in [(vpath, "python -m src.calibration"), (tpath, "python -m src.common_tuning --final-only --include-test --include-forward"),
                       (RESULTS_DIR / f"calibrators{tag}.joblib", "python -m src.calibration")]:
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. Run `{hint}` first.")
    val, test = pd.read_csv(vpath), pd.read_csv(tpath)
    fitted = load_calibrators(RESULTS_DIR / f"calibrators{tag}.joblib")
    models = [m for m in fitted if f"prob_{m}" in test.columns and f"cal_{m}" in val.columns]
    yv, yt = val["y"].to_numpy(dtype=int), test["y"].to_numpy(dtype=int)
    print(f"validation {len(yv):,} strikes ({yv.mean():.4f} damaging) | test {len(yt):,} strikes ({yt.mean():.4f} damaging)")

    # ---- 1. scores on validation and test, raw and calibrated ----
    metric_rows, cal_test, cal_val = [], {}, {}
    for m in models:
        raw_v, raw_t = val[f"prob_{m}"].to_numpy(float), test[f"prob_{m}"].to_numpy(float)
        cal_val[m] = val[f"cal_{m}"].to_numpy(float)                 # leave-one-year-out calibrated validation
        cal_test[m] = fitted[m]["calibrator"].transform(raw_t)        # calibrator fitted on validation only
        for split, version, y, p in [("validation", "raw", yv, raw_v), (eval_split, "raw", yt, raw_t),
                                     (eval_split, f"calibrated ({fitted[m]['method']})", yt, cal_test[m])]:
            metric_rows.append(dict(model=NAMES.get(m, m), split=split, version=version, roc_auc=float(roc_auc_score(y, p)), **metrics(y, p)))
    metric_df = pd.DataFrame(metric_rows)

    # ---- 2. cost-sensitive decisions: threshold chosen on validation, scored on test ----
    rows, alerts = [], {}
    for m in models:
        for r in RATIOS:
            tau_opt = float(GRID[int(np.argmin(cost_curve(yv, cal_val[m], r)))])
            for policy, tau in [("validation-optimal", tau_opt), ("Bayes", 1.0 / (r + 1))]:
                alert = cal_test[m] >= tau
                alerts[(m, r, policy)] = alert
                rows.append(dict(model=NAMES.get(m, m), model_key=m, ratio=r, policy=policy, threshold=tau,
                                 **policy_stats(yt, alert, r)))
    table = pd.DataFrame(rows)

    # ---- 3. bootstrap intervals for the saving, resampling test strikes ----
    rng = np.random.default_rng(SEED)
    n = len(yt)
    sav = {k: np.empty(boot) for k in alerts}
    for b in range(boot):
        idx = rng.integers(0, n, n)
        yb = yt[idx]
        prev = yb.mean()
        for (m, r, policy), alert in alerts.items():
            ab = alert[idx]
            fn = int((~ab & (yb == 1)).sum()); fp = int((ab & (yb == 0)).sum())
            naive = min(r * prev, 1 - prev)
            sav[(m, r, policy)][b] = 100 * (naive - (r * fn + fp) / n) / naive
    table["savings_lo"] = [np.percentile(sav[(k, r, p)], 2.5) for k, r, p in zip(table.model_key, table.ratio, table.policy)]
    table["savings_hi"] = [np.percentile(sav[(k, r, p)], 97.5) for k, r, p in zip(table.model_key, table.ratio, table.policy)]

    if save:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        metric_df.to_csv(RESULTS_DIR / f"{prefix}_metrics{tag}.csv", index=False)
        table.drop(columns="model_key").to_csv(RESULTS_DIR / f"{prefix}_thresholds{tag}.csv", index=False)
        plot(table, FIGURES_DIR / f"{prefix}_cost_savings{tag}.png")

        # Save threshold-region calibration plot & bands on test/forward split (Reviewer Comment 8)
        model_probs = {
            NAMES.get(m, m): (test[f"prob_{m}"].to_numpy(float), cal_test[m], fitted[m]["method"])
            for m in models
        }
        plot_threshold_region_calibration(
            yt, model_probs, FIGURES_DIR / f"{prefix}_calibration_threshold_region{tag}.png",
            title_prefix=f"{'Test (2025)' if eval_split == 'test' else eval_split}"
        )
        band_payload = {
            "split": eval_split,
            "tag": tag,
            "n": int(len(yt)),
            "damage_rate": float(yt.mean()),
            "models": {
                NAMES.get(m, m): {
                    "chosen_method": fitted[m]["method"],
                    "raw_metrics": metrics(yt, test[f"prob_{m}"].to_numpy(float)),
                    "cal_metrics": metrics(yt, cal_test[m]),
                    "raw_bands": threshold_band_calibration(yt, test[f"prob_{m}"].to_numpy(float)),
                    "cal_bands": threshold_band_calibration(yt, cal_test[m]),
                }
                for m in models
            },
        }
        (RESULTS_DIR / f"calibration_threshold_bands_{prefix}{tag}.json").write_text(json.dumps(band_payload, indent=2) + "\n")
    return metric_df, table


def plot(table, path):
    palette = {"CatBoost (native)": "#1f77b4", "XGBoost": "#ff7f0e", "LightGBM": "#2ca02c", "Random forest": "#9467bd",
               "Neural network": "#8c564b", "Logistic regression": "#7f7f7f", "Species-size rule (baseline)": "#bcbd22"}
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    t = table[table.policy == "validation-optimal"]
    for name, g in t.groupby("model"):
        g = g.sort_values("ratio")
        axes[0].plot(g["ratio"], g["savings_pct"], marker="o", linewidth=2.2 if "CatBoost" in name else 1.4,
                     color=palette.get(name), label=name)
        if "CatBoost" in name:
            axes[0].fill_between(g["ratio"], g["savings_lo"], g["savings_hi"], color=palette.get(name), alpha=0.18)
    axes[0].set_xlabel("Cost ratio r (a missed damaging strike costs r times a false alarm)")
    axes[0].set_ylabel("Cost saved against the best no-model policy (%)")
    axes[0].set_title("2025 test year: saving with the validation-chosen threshold", loc="left", fontsize=10.5)
    axes[0].set_xticks(RATIOS); axes[0].grid(alpha=0.3); axes[0].legend(fontsize=8, loc="lower right")
    for name, g in t.groupby("model"):
        g = g.sort_values("ratio")
        axes[1].plot(g["ratio"], g["threshold"], marker="o", linewidth=1.4, color=palette.get(name), label=name)
    axes[1].plot(RATIOS, [1 / (r + 1) for r in RATIOS], color="black", linestyle="--", linewidth=1.8, label="Bayes 1/(r+1)")
    axes[1].set_xlabel("Cost ratio r"); axes[1].set_ylabel("Decision threshold on the calibrated probability")
    axes[1].set_title("Threshold chosen on validation", loc="left", fontsize=10.5)
    axes[1].set_xticks(RATIOS); axes[1].grid(alpha=0.3); axes[1].legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Final evaluation on the 2025 test year.")
    parser.add_argument("--boot", type=int, default=1000)
    parser.add_argument("--quick", action="store_true", help="100 resamples.")
    parser.add_argument("--split", default="test", choices=["test", "forward2026"],
                        help="test: the 2025 test year. forward2026: the partial year 2026, a forward check.")
    parser.add_argument("--tag", default="", help="Suffix of the predictions files to use and of the output files, e.g. _common for the common tuning protocol.")
    args = parser.parse_args()
    if args.split == "test":
        print("NOTE: this scores the 2025 test year. It should be run once, after every modeling decision is final.\n")
    metric_df, table = run(100 if args.quick else args.boot, tag=args.tag, eval_split=args.split)

    print("\n=== Scores: validation (2023-2024) against test (2025) ===")
    cols = ["model", "split", "version", "pr_auc", "roc_auc", "brier", "ece", "mean_pred_over_observed", "cal_slope"]
    print(metric_df[cols].round(4).to_string(index=False))

    print("\n=== Test-year saving (%) against the best no-model policy, with 95% interval ===")
    for policy in POLICIES:
        print(f"\n--- threshold: {policy} ---")
        t = table[table.policy == policy]
        piv = t.assign(cell=lambda d: d.apply(lambda r: f"{r.savings_pct:5.1f} ({r.savings_lo:4.1f} to {r.savings_hi:4.1f})", axis=1)) \
               .pivot(index="model", columns="ratio", values="cell")
        print(piv.to_string())

    print("\n=== Best model (CatBoost): thresholds and operating point on the test year ===")
    c = table[(table.model_key == "cb")] if "cb" in set(table.model_key) else table[table.model == table.model.iloc[0]]
    print(c[["ratio", "policy", "threshold", "expected_cost", "never_alert_cost", "savings_pct", "precision", "recall", "alert_rate"]]
          .round(4).to_string(index=False))
    print(f"\nSaved results to {RESULTS_DIR} and figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()