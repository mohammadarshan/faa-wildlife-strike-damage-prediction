"""Calibration of the final models' predicted probabilities, using the VALIDATION years only.

Run from the repo root, after `python -m src.final_predictions`:
    python -m src.calibration

For each model it compares the raw probabilities with three recalibrations fitted on validation:
  shift     one number added on the log-odds scale (fixes a too-high or too-low average)
  platt     logistic regression on the log-odds (a shift plus a stretch)
  isotonic  a free-form increasing step function
Every calibrator is fitted by "leave one year out" inside validation (fit on 2023, score 2024, and the other way
round), so no probability is scored by a calibrator that has seen its own year. The method with the lowest
Brier score is then refitted on all validation years and saved for the final test evaluation (a simpler method wins a tie:
shift before platt before isotonic, when the Brier scores differ by less than 0.00005).
Test (2025) is never touched here.
"""
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

from src.data_loading import ROOT

RESULTS_DIR = ROOT / "reports" / "results"
FIGURES_DIR = ROOT / "reports" / "figures"
EPS = 1e-6
NAMES = {"lr": "Logistic regression", "rf": "Random forest", "xgb": "XGBoost", "lgb": "LightGBM",
         "cb": "CatBoost (native)", "nn": "Neural network"}
METHODS = ["shift", "platt", "isotonic"]


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


# ----------------------------------------------------------------------------------------------
# Calibrators
# ----------------------------------------------------------------------------------------------
class Shift:
    """p' = expit(logit(p) + b), with b chosen to minimize log loss."""
    def fit(self, p, y):
        z = logit(p)
        y = np.asarray(y, dtype=float)
        def nll(b):
            q = np.clip(expit(z + b), EPS, 1 - EPS)
            return -np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))
        self.b_ = float(minimize_scalar(nll, bounds=(-4, 4), method="bounded").x)
        return self

    def transform(self, p):
        return expit(logit(p) + self.b_)


class Platt:
    """p' = expit(a * logit(p) + b), fitted by logistic regression."""
    def fit(self, p, y):
        self.lr_ = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p).reshape(-1, 1), np.asarray(y, dtype=int))
        return self

    def transform(self, p):
        return self.lr_.predict_proba(logit(p).reshape(-1, 1))[:, 1]


class Isotonic:
    def fit(self, p, y):
        self.iso_ = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(np.asarray(p, dtype=float), np.asarray(y, dtype=float))
        return self

    def transform(self, p):
        return self.iso_.predict(np.asarray(p, dtype=float))


CALIBRATORS = {"shift": Shift, "platt": Platt, "isotonic": Isotonic}


# ----------------------------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------------------------
def ece(y, p, n_bins=10):
    """Expected calibration error with equal-count bins (uniform bins leave the top bins nearly empty here)."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    order = np.argsort(p)
    total = 0.0
    for idx in np.array_split(order, n_bins):
        total += len(idx) / len(y) * abs(y[idx].mean() - p[idx].mean())
    return float(total)


def slope_intercept(y, p):
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p).reshape(-1, 1), np.asarray(y, dtype=int))
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def metrics(y, p):
    y = np.asarray(y, dtype=int)
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    slope, intercept = slope_intercept(y, p)
    return {
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p)),
        "ece": ece(y, p),
        "mean_pred_over_observed": float(p.mean() / y.mean()),
        "cal_slope": slope,
        "cal_intercept": intercept,
        "pr_auc": float(average_precision_score(y, p)),
    }


def cross_fit(method, p, y, years):
    """Leave-one-year-out calibrated probabilities: each year is scored by a calibrator fitted on the other years."""
    out = np.empty(len(p), dtype=float)
    for yr in np.unique(years):
        te = years == yr
        out[te] = CALIBRATORS[method]().fit(p[~te], y[~te]).transform(p[te])
    return out


def run_calibration(save=True, tag=""):
    path = RESULTS_DIR / f"predictions_validation{tag}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run `python -m src.final_predictions` first.")
    df = pd.read_csv(path)
    y = df["y"].to_numpy(dtype=int)
    years = df["INCIDENT_YEAR"].to_numpy()
    models = [c[5:] for c in df.columns if c.startswith("prob_")]
    print(f"{len(df):,} validation strikes, years {sorted(np.unique(years).tolist())}, "
          f"damage rate {y.mean():.4f}, models: {models}")

    rows, calibrated, fitted = [], df.copy(), {}
    for m in models:
        p = df[f"prob_{m}"].to_numpy(dtype=float)
        results = {"raw": (p, metrics(y, p))}
        for method in METHODS:
            q = cross_fit(method, p, y, years)
            results[method] = (q, metrics(y, q))
        lowest = min(results[k][1]["brier"] for k in METHODS)
        best = next(k for k in METHODS if results[k][1]["brier"] <= lowest + 5e-5)   # simplest method within 0.00005 of the best
        for k, (_, mt) in results.items():
            rows.append(dict(model=NAMES.get(m, m), method=k, chosen=(k == best), **mt))
        calibrated[f"cal_{m}"] = results[best][0]
        fitted[m] = {"method": best, "calibrator": CALIBRATORS[best]().fit(p, y)}   # refit on all validation years
        print(f"  {NAMES.get(m, m)}: best method '{best}' "
              f"(Brier {results['raw'][1]['brier']:.4f} -> {results[best][1]['brier']:.4f})")

    table = pd.DataFrame(rows)
    if save:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        table.to_csv(RESULTS_DIR / f"calibration_val{tag}.csv", index=False)
        calibrated.to_csv(RESULTS_DIR / f"predictions_validation_calibrated{tag}.csv", index=False)
        joblib.dump(fitted, RESULTS_DIR / f"calibrators{tag}.joblib")
        n = len(models)
        ncols = 3
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 4.6 * nrows), squeeze=False)
        for ax, m in zip(axes.ravel(), models):
            p, q = df[f"prob_{m}"].to_numpy(dtype=float), calibrated[f"cal_{m}"].to_numpy(dtype=float)
            ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1)
            top = 0.05
            for arr, label, color in [(p, "raw", "#C0504D"), (q, f"calibrated ({fitted[m]['method']})", "#1F3A5F")]:
                frac, mean = calibration_curve(y, arr, n_bins=10, strategy="quantile")
                ax.plot(mean, frac, marker="o", linewidth=1.6, color=color, label=label)
                top = max(top, float(mean.max()), float(frac.max()))
            ax.set_xlim(0, min(1, top * 1.15)); ax.set_ylim(0, min(1, top * 1.15))
            b0 = table[(table.model == NAMES.get(m, m)) & (table.method == "raw")].brier.iloc[0]
            b1 = table[(table.model == NAMES.get(m, m)) & (table.chosen)].brier.iloc[0]
            ax.set_title(f"{NAMES.get(m, m)}  (Brier {b0:.4f} to {b1:.4f})", fontsize=10)
            ax.set_xlabel("Mean predicted probability"); ax.set_ylabel("Observed damage rate")
            ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="upper left")
        for ax in axes.ravel()[n:]:
            ax.axis("off")
        fig.suptitle("Validation calibration before and after recalibration (2023-2024, equal-count bins)", fontsize=12)
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"val_calibration_before_after{tag}.png", dpi=150)
        plt.close(fig)
    return table


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Recalibrate the validation probabilities.")
    parser.add_argument("--tag", default="", help="Suffix of the predictions files to use and of the output files, e.g. _common for the common tuning protocol.")
    args = parser.parse_args()
    table = run_calibration(save=True, tag=args.tag)
    cols = ["model", "method", "chosen", "brier", "log_loss", "ece", "mean_pred_over_observed", "cal_slope", "cal_intercept", "pr_auc"]
    print("\n=== Calibration on validation (calibrators scored leave-one-year-out) ===")
    print(table[cols].round(4).to_string(index=False))
    print(f"\nSaved results to {RESULTS_DIR} and figures to {FIGURES_DIR}")


if __name__ == "__main__":
    # Run the imported copy of this module, so that the calibrators saved to calibrators.joblib are stored under the
    # name 'src.calibration' and can be loaded from other scripts (classes defined in a script are stored as '__main__').
    from src.calibration import main as _main
    _main()