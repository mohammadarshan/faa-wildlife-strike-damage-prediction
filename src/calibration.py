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
import json
from pathlib import Path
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
         "cb": "CatBoost (native)", "nn": "Neural network", "size": "Species-size rule (baseline)"}
METHODS = ["shift", "platt", "isotonic"]
PROB_BANDS = [(0.0, 0.05), (0.05, 0.09), (0.09, 0.17), (0.17, 0.25), (0.25, 0.50), (0.50, 1.01)]
KEY_BAYES_THRESHOLDS = [(10, 1.0 / 11.0), (5, 1.0 / 6.0), (3, 1.0 / 4.0)]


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


def tail_ece(y, p, min_p: float, n_bins: int = 5):
    """Equal-count ECE restricted to the actionable upper-risk tail p >= min_p."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    mask = p >= min_p
    if mask.sum() < 20:
        return float("nan")
    ym, pm = y[mask], p[mask]
    order = np.argsort(pm)
    total = 0.0
    for idx in np.array_split(order, min(n_bins, len(order))):
        if len(idx):
            total += len(idx) / len(ym) * abs(ym[idx].mean() - pm[idx].mean())
    return float(total)


def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    phat = k / n
    denom = 1.0 + z * z / n
    center = (phat + z * z / (2.0 * n)) / denom
    half = (z / denom) * np.sqrt((phat * (1.0 - phat) + z * z / (4.0 * n)) / n)
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def threshold_band_calibration(y, p, bands=PROB_BANDS) -> list[dict]:
    """Observed vs. mean predicted probability across clinically/operationally meaningful risk bands."""
    y, p = np.asarray(y, dtype=int), np.asarray(p, dtype=float)
    out = []
    for lo, hi in bands:
        mask = (p >= lo) & (p < hi)
        n = int(mask.sum())
        k = int(y[mask].sum()) if n else 0
        obs = float(k / n) if n else float("nan")
        pred = float(p[mask].mean()) if n else float("nan")
        ci_lo, ci_hi = _wilson_ci(k, n)
        out.append({
            "band": f"[{lo:.2f}, {min(hi, 1.0):.2f}{']' if hi > 1.0 else ')'}",
            "n": n,
            "damaged": k,
            "mean_pred": round(pred, 4) if n else None,
            "obs_rate": round(obs, 4) if n else None,
            "ci_lo": round(ci_lo, 4) if n else None,
            "ci_hi": round(ci_hi, 4) if n else None,
            "obs_minus_pred": round(obs - pred, 4) if n else None,
            "obs_over_pred": round(obs / pred, 3) if (n and pred > 0) else None,
        })
    return out


def plot_threshold_region_calibration(y, model_probs: dict[str, tuple[np.ndarray, np.ndarray, str]], path: Path, title_prefix: str = "Validation"):
    """Plot uniform-bin [0, 1] reliability diagram + zoomed [0.05, 0.35] operating threshold region with 95% Wilson CIs."""
    y = np.asarray(y, dtype=int)
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.4))
    palette = {
        "CatBoost (native)": "#1f77b4",
        "XGBoost": "#ff7f0e",
        "LightGBM": "#2ca02c",
        "Random forest": "#9467bd",
        "Neural network": "#8c564b",
        "Logistic regression": "#7f7f7f",
        "Species-size rule (baseline)": "#bcbd22",
    }

    # Left panel: uniform bins across [0, 1] (raw vs calibrated for CatBoost + calibrated others)
    axes[0].plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1.2, label="Perfect calibration")
    for name, (raw_p, cal_p, method) in model_probs.items():
        if "baseline" in name.lower():
            continue
        frac, mean = calibration_curve(y, cal_p, n_bins=10, strategy="uniform")
        lw = 2.2 if "CatBoost" in name else 1.4
        axes[0].plot(mean, frac, marker="o", linewidth=lw, color=palette.get(name), label=f"{name} ({method})")
    axes[0].set_xlim(0.0, 1.0)
    axes[0].set_ylim(0.0, 1.0)
    axes[0].set_xlabel("Mean predicted damage probability")
    axes[0].set_ylabel("Observed damage rate")
    axes[0].set_title(f"{title_prefix}: Uniform-Bin Reliability Across [0, 1]", fontsize=10.5)
    axes[0].grid(alpha=0.3)
    axes[0].legend(loc="upper left", fontsize=8)

    # Right panel: zoomed threshold region [0.04, 0.38] for CatBoost raw vs calibrated + XGBoost/LightGBM with Wilson CIs
    axes[1].plot([0, 0.40], [0, 0.40], color="gray", linestyle="--", linewidth=1.2, label="Perfect calibration")
    zoom_edges = [0.04, 0.07, 0.10, 0.14, 0.18, 0.23, 0.30, 0.40]
    for name, (raw_p, cal_p, method) in model_probs.items():
        if name not in ("CatBoost (native)", "XGBoost", "LightGBM"):
            continue
        series_list = [(raw_p, f"{name} raw", "--", 0.55), (cal_p, f"{name} cal ({method})", "-", 1.0)] if "CatBoost" in name else [(cal_p, f"{name} cal ({method})", "-", 0.85)]
        for arr, lbl, ls, alpha in series_list:
            xs, ys, lo_err, hi_err = [], [], [], []
            for lo, hi in zip(zoom_edges[:-1], zoom_edges[1:]):
                m = (arr >= lo) & (arr < hi)
                n = int(m.sum())
                if n >= 20:
                    k = int(y[m].sum())
                    obs = k / n
                    c_lo, c_hi = _wilson_ci(k, n)
                    xs.append(float(arr[m].mean()))
                    ys.append(obs)
                    lo_err.append(max(0.0, obs - c_lo))
                    hi_err.append(max(0.0, c_hi - obs))
            if xs:
                axes[1].errorbar(xs, ys, yerr=[lo_err, hi_err], fmt="o", linestyle=ls, linewidth=1.8 if "CatBoost" in name else 1.3,
                                 capsize=3, alpha=alpha, color=palette.get(name), label=lbl)
    for r, tau in KEY_BAYES_THRESHOLDS:
        axes[1].axvline(tau, color="black", linestyle=":", linewidth=1.1, alpha=0.65)
        axes[1].text(tau + 0.004, 0.375, f"{r}:1\n({tau:.2f})", fontsize=7.5, va="top")
    axes[1].set_xlim(0.03, 0.40)
    axes[1].set_ylim(0.0, 0.40)
    axes[1].set_xlabel("Mean predicted damage probability")
    axes[1].set_ylabel("Observed damage rate (95% Wilson CI)")
    axes[1].set_title(f"{title_prefix}: Calibration Around 3:1–10:1 Decision Thresholds", fontsize=10.5)
    axes[1].grid(alpha=0.3)
    axes[1].legend(loc="upper left", fontsize=7.8)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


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
        "tail_ece_05": tail_ece(y, p, 0.05),
        "tail_ece_09": tail_ece(y, p, 0.09),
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

        # Threshold-region reliability plot & band-by-band JSON (Reviewer Comment 8)
        model_probs = {
            NAMES.get(m, m): (df[f"prob_{m}"].to_numpy(dtype=float), calibrated[f"cal_{m}"].to_numpy(dtype=float), fitted[m]["method"])
            for m in models
        }
        plot_threshold_region_calibration(
            y, model_probs, FIGURES_DIR / f"val_calibration_threshold_region{tag}.png", title_prefix="Validation (2023–2024)"
        )
        band_payload = {
            "split": "validation",
            "tag": tag,
            "n": int(len(y)),
            "damage_rate": float(y.mean()),
            "models": {
                NAMES.get(m, m): {
                    "chosen_method": fitted[m]["method"],
                    "raw_metrics": metrics(y, df[f"prob_{m}"].to_numpy(dtype=float)),
                    "cal_metrics": metrics(y, calibrated[f"cal_{m}"].to_numpy(dtype=float)),
                    "raw_bands": threshold_band_calibration(y, df[f"prob_{m}"].to_numpy(dtype=float)),
                    "cal_bands": threshold_band_calibration(y, calibrated[f"cal_{m}"].to_numpy(dtype=float)),
                }
                for m in models
            },
        }
        (RESULTS_DIR / f"calibration_threshold_bands_val{tag}.json").write_text(json.dumps(band_payload, indent=2) + "\n")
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