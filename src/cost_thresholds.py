"""Phase 5 cost-sensitive threshold analysis across FN:FP cost ratios 3:1 to 10:1.

Run from the repo root:
    .venv/bin/python -m src.cost_thresholds

Refits the locked Phase 4 tuned boosting models (XGBoost, LightGBM, CatBoost
native) plus the One-Feature (SIZE) baseline on TRAIN (2014-2022) and evaluates
cost-sensitive decision thresholds strictly on VALIDATION (2023-2024).
Test (2025) is never touched here.

Cost formulation (per strike):
    Expected Cost(tau; r) = (r * FN(tau) + 1 * FP(tau)) / N
where r in {3, 4, 5, 6, 7, 8, 9, 10} is the FN:FP cost ratio (missed damaging
strike vs. false alarm). For calibrated probabilities, the theoretical
Bayes-optimal threshold is tau_bayes = 1 / (r + 1).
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

from src.baselines import run_baselines
from src.boosting import _prepare_catboost_native
from src.boosting_tuning import _make_catboost_model, _make_lgb_model, _make_xgb_model
from src.data_loading import ROOT
from src.evaluation import sanitize_feature_names
from src.preprocessing import make_matrices

RESULTS_DIR = ROOT / "reports" / "results"
FIGURES_DIR = ROOT / "reports" / "figures"
BEST_PARAMS_PATH = RESULTS_DIR / "boosting_tuning_best_params.json"
SEED = 42
DEFAULT_RATIOS = [3, 4, 5, 6, 7, 8, 9, 10]
KEY_PLOT_RATIOS = [3, 5, 8, 10]


def load_tuned_params(path: Path = BEST_PARAMS_PATH) -> dict:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run `.venv/bin/python -m src.boosting_tuning` first."
        )
    return json.loads(path.read_text())


def expected_cost_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    fn_fp_ratio: float,
    thresholds: np.ndarray,
) -> np.ndarray:
    """Vectorized expected cost per strike across a grid of thresholds."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    # Sort predictions descending so cumulative TP / FP are computed in O(N log N)
    order = np.argsort(y_prob)[::-1]
    p_sorted = y_prob[order]
    y_sorted = y_true[order]

    total_pos = int(y_sorted.sum())
    cum_tp = np.cumsum(y_sorted)
    cum_fp = np.cumsum(1 - y_sorted)

    # For each threshold tau, count items with p >= tau
    # Since p_sorted is descending, searchsorted on -p_sorted with side="right" gives count >= tau
    k = np.searchsorted(-p_sorted, -thresholds, side="right")
    tp = np.where(k > 0, cum_tp[np.clip(k - 1, 0, n - 1)], 0)
    fp = np.where(k > 0, cum_fp[np.clip(k - 1, 0, n - 1)], 0)
    fn = total_pos - tp
    return (fn_fp_ratio * fn + fp) / n


def threshold_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float, fn_fp_ratio: float) -> dict:
    """Compute confusion counts, precision, recall, F1, alert rate, and expected cost at a threshold."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = (np.asarray(y_prob, dtype=float) >= threshold).astype(int)
    n = len(y_true)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    cost = (fn_fp_ratio * fn + fp) / n
    return {
        "threshold": float(threshold),
        "expected_cost": float(cost),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "alert_rate": float((tp + fp) / n),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def evaluate_cost_grid(
    model_probs: dict[str, tuple[np.ndarray, np.ndarray]],
    ratios: list[int] = DEFAULT_RATIOS,
    n_grid: int = 500,
) -> tuple[pd.DataFrame, dict[tuple[str, int], tuple[np.ndarray, np.ndarray]]]:
    """Sweep thresholds [0.005, 0.95] for each model and FN:FP cost ratio."""
    thresholds = np.linspace(0.005, 0.95, n_grid)
    rows = []
    curves = {}

    for model_name, (y_true, y_prob) in model_probs.items():
        y_true = np.asarray(y_true, dtype=int)
        y_prob = np.asarray(y_prob, dtype=float)
        prevalence = float(y_true.mean())

        for r in ratios:
            costs = expected_cost_curve(y_true, y_prob, fn_fp_ratio=r, thresholds=thresholds)
            curves[(model_name, r)] = (thresholds, costs)

            best_idx = int(np.argmin(costs))
            opt_tau = float(thresholds[best_idx])
            opt_stats = threshold_metrics(y_true, y_prob, opt_tau, fn_fp_ratio=r)

            bayes_tau = 1.0 / (r + 1.0)
            bayes_stats = threshold_metrics(y_true, y_prob, bayes_tau, fn_fp_ratio=r)

            never_alert_cost = float(r * prevalence)
            always_alert_cost = float(1.0 - prevalence)
            naive_best_cost = min(never_alert_cost, always_alert_cost)
            savings_vs_naive_pct = 100.0 * (naive_best_cost - opt_stats["expected_cost"]) / naive_best_cost

            rows.append(
                {
                    "model": model_name,
                    "fn_fp_ratio": int(r),
                    "bayes_threshold": round(bayes_tau, 4),
                    "opt_threshold": round(opt_tau, 4),
                    "opt_expected_cost": opt_stats["expected_cost"],
                    "bayes_expected_cost": bayes_stats["expected_cost"],
                    "never_alert_cost": never_alert_cost,
                    "savings_vs_naive_pct": savings_vs_naive_pct,
                    "opt_precision": opt_stats["precision"],
                    "opt_recall": opt_stats["recall"],
                    "opt_f1": opt_stats["f1"],
                    "opt_alert_rate": opt_stats["alert_rate"],
                    "opt_tp": opt_stats["tp"],
                    "opt_fp": opt_stats["fp"],
                    "opt_fn": opt_stats["fn"],
                }
            )

    return pd.DataFrame(rows), curves


def plot_cost_curves_by_ratio(
    summary_df: pd.DataFrame,
    curves: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]],
    model_names: list[str],
    prevalence: float,
    path: Path,
    ratios: list[int] = KEY_PLOT_RATIOS,
) -> None:
    """2x2 panel of expected cost per strike vs. threshold for key FN:FP cost ratios."""
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.0), sharex=True)
    axes_flat = axes.ravel()
    palette = {
        "CatBoost native (tuned)": "#1f77b4",
        "XGBoost (tuned)": "#ff7f0e",
        "LightGBM (tuned)": "#2ca02c",
        "Baseline: One-Feature (SIZE)": "#7f7f7f",
    }

    for ax, r in zip(axes_flat, ratios):
        never_cost = r * prevalence
        bayes_tau = 1.0 / (r + 1.0)
        for name in model_names:
            thr, costs = curves[(name, r)]
            color = palette.get(name, None)
            ls = "--" if "Baseline" in name else "-"
            lw = 2.2 if "CatBoost" in name else 1.7
            row = summary_df[(summary_df["model"] == name) & (summary_df["fn_fp_ratio"] == r)].iloc[0]
            ax.plot(
                thr,
                costs,
                label=f"{name} (min={row['opt_expected_cost']:.4f} @ {row['opt_threshold']:.2f})",
                color=color,
                linestyle=ls,
                linewidth=lw,
            )
            ax.scatter([row["opt_threshold"]], [row["opt_expected_cost"]], color=color, s=28, zorder=5)

        ax.axhline(never_cost, color="#d62728", linestyle=":", linewidth=1.4, label=f"Never alert ({never_cost:.4f})")
        ax.axvline(bayes_tau, color="black", linestyle="-.", linewidth=1.1, alpha=0.7, label=f"Bayes 1/(r+1) = {bayes_tau:.3f}")
        ax.set_title(f"FN:FP Cost Ratio = {r}:1")
        ax.set_xlim(0.0, 0.65)
        ax.set_ylim(0.0, min(never_cost * 1.35, 0.55))
        ax.set_ylabel("Expected Cost per Strike")
        ax.grid(alpha=0.3)
        ax.legend(loc="upper right", fontsize=7.8)

    axes_flat[2].set_xlabel("Decision Threshold (Predicted Damage Probability)")
    axes_flat[3].set_xlabel("Decision Threshold (Predicted Damage Probability)")
    fig.suptitle("Validation Cost-Sensitive Threshold Curves (2023–2024)", fontsize=13.5)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_cost_summary_ratios(summary_df: pd.DataFrame, model_names: list[str], path: Path) -> None:
    """Two-panel summary across FN:FP ratios 3:1 to 10:1: savings vs. naive & threshold tracking."""
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2))
    palette = {
        "CatBoost native (tuned)": "#1f77b4",
        "XGBoost (tuned)": "#ff7f0e",
        "LightGBM (tuned)": "#2ca02c",
        "Baseline: One-Feature (SIZE)": "#7f7f7f",
    }

    for name in model_names:
        sub = summary_df[summary_df["model"] == name].sort_values("fn_fp_ratio")
        color = palette.get(name, None)
        ls = "--" if "Baseline" in name else "-"
        axes[0].plot(
            sub["fn_fp_ratio"],
            sub["savings_vs_naive_pct"],
            marker="o",
            linewidth=2.0,
            linestyle=ls,
            color=color,
            label=name,
        )
        if "Baseline" not in name:
            axes[1].plot(
                sub["fn_fp_ratio"],
                sub["opt_threshold"],
                marker="o",
                linewidth=1.9,
                color=color,
                label=f"{name} (empirical)",
            )

    ratios = sorted(summary_df["fn_fp_ratio"].unique())
    bayes_vals = [1.0 / (r + 1.0) for r in ratios]
    axes[1].plot(ratios, bayes_vals, color="black", linestyle="--", linewidth=1.8, label="Theoretical Bayes 1/(r+1)")

    axes[0].set_title("Cost Reduction vs. Never-Alert Baseline")
    axes[0].set_xlabel("FN:FP Cost Ratio (r:1)")
    axes[0].set_ylabel("Expected Cost Reduction (%)")
    axes[0].set_xticks(ratios)
    axes[0].set_xticklabels([f"{r}:1" for r in ratios])
    axes[0].grid(alpha=0.3)
    axes[0].legend(loc="lower right", fontsize=8.5)

    axes[1].set_title("Optimal Threshold vs. Theoretical Bayes Threshold")
    axes[1].set_xlabel("FN:FP Cost Ratio (r:1)")
    axes[1].set_ylabel("Decision Threshold")
    axes[1].set_xticks(ratios)
    axes[1].set_xticklabels([f"{r}:1" for r in ratios])
    axes[1].grid(alpha=0.3)
    axes[1].legend(loc="upper right", fontsize=8.5)

    fig.suptitle("Cost-Sensitive Operating Summary Across 3:1 to 10:1 Ratios (Validation 2023–2024)", fontsize=13)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_cost_thresholds(
    scheme: str = "main",
    ratios: list[int] = DEFAULT_RATIOS,
    seed: int = SEED,
    save: bool = True,
):
    """Fit locked tuned boosting models + SIZE baseline on train and evaluate cost curves on validation."""
    cfg = load_tuned_params()
    balanced = bool(cfg.get("balanced", False))

    _, baseline_curves, _ = run_baselines(scheme, save=False)

    # Encoded matrices (XGBoost & LightGBM)
    mat_mi = make_matrices(scheme, add_missing_indicators=True, scale=False, seed=seed)
    X_tr = sanitize_feature_names(mat_mi["train"][0])
    y_tr = np.asarray(mat_mi["train"][1], dtype=int)
    X_va = sanitize_feature_names(mat_mi["validation"][0])
    y_va = np.asarray(mat_mi["validation"][1], dtype=int)

    scale_pos = float((y_tr == 0).sum() / (y_tr == 1).sum()) if balanced else 1.0

    xgb_cfg = cfg["models"]["xgb"]
    xgb_model = _make_xgb_model(
        xgb_cfg["params"], scale_pos=scale_pos, n_estimators=int(xgb_cfg["best_iteration"]) + 100, seed=seed
    )
    xgb_model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
    xgb_p = xgb_model.predict_proba(X_va)[:, 1]

    lgb_cfg = cfg["models"]["lgb"]
    lgb_model = _make_lgb_model(
        lgb_cfg["params"], balanced=balanced, n_estimators=int(lgb_cfg["best_iteration"]) + 100, seed=seed
    )
    lgb_model.fit(
        X_tr,
        y_tr,
        eval_set=[(X_va, y_va)],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )
    lgb_p = lgb_model.predict_proba(X_va)[:, 1]

    # Native categoricals (CatBoost)
    (X_tr_nat, y_tr_nat), (X_va_nat, y_va_nat), cat_cols = _prepare_catboost_native(scheme)
    cb_cfg = cfg["models"]["catboost"]
    cb_model = _make_catboost_model(
        cb_cfg["params"], balanced=balanced, iterations=int(cb_cfg["best_iteration"]) + 100, seed=seed
    )
    cb_model.fit(X_tr_nat, y_tr_nat, cat_features=cat_cols, eval_set=(X_va_nat, y_va_nat), use_best_model=True)
    cb_p = cb_model.predict_proba(X_va_nat)[:, 1]

    model_probs = {
        "CatBoost native (tuned)": (y_va_nat, cb_p),
        "XGBoost (tuned)": (y_va, xgb_p),
        "LightGBM (tuned)": (y_va, lgb_p),
        "Baseline: One-Feature (SIZE)": baseline_curves["Baseline: One-Feature (SIZE)"],
    }

    summary_df, curves = evaluate_cost_grid(model_probs, ratios=ratios)

    if save:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        summary_df.to_csv(RESULTS_DIR / "cost_thresholds_val.csv", index=False)

        payload = {
            "scheme": scheme,
            "val_prevalence": float(y_va.mean()),
            "ratios": list(ratios),
            "rows": summary_df.to_dict(orient="records"),
        }
        (RESULTS_DIR / "cost_thresholds_val.json").write_text(json.dumps(payload, indent=2) + "\n")

        model_names = list(model_probs.keys())
        plot_cost_curves_by_ratio(
            summary_df,
            curves,
            model_names=model_names,
            prevalence=float(y_va.mean()),
            path=FIGURES_DIR / "val_cost_curves_by_ratio.png",
        )
        plot_cost_summary_ratios(
            summary_df,
            model_names=model_names,
            path=FIGURES_DIR / "val_cost_summary_ratios.png",
        )

    return summary_df


def main():
    parser = argparse.ArgumentParser(description="Phase 5 cost-sensitive threshold curves (3:1 to 10:1).")
    parser.add_argument("--scheme", default="main", choices=["main", "all_years", "random"])
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    summary_df = run_cost_thresholds(scheme=args.scheme, ratios=DEFAULT_RATIOS, seed=args.seed, save=True)
    cols = [
        "model", "fn_fp_ratio", "bayes_threshold", "opt_threshold",
        "opt_expected_cost", "bayes_expected_cost", "never_alert_cost",
        "savings_vs_naive_pct", "opt_precision", "opt_recall", "opt_alert_rate",
    ]
    print(f"=== Validation Cost-Sensitive Thresholds ({args.scheme}, FN:FP 3:1 to 10:1) ===")
    for model_name, grp in summary_df.groupby("model", sort=False):
        print(f"\n--- {model_name} ---")
        print(grp[cols[1:]].round(4).to_string(index=False))

    print(f"\nSaved cost-threshold artifacts to {RESULTS_DIR} and figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
