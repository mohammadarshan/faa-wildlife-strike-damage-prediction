"""Slice analysis: how well the final models rank damaging strikes within subsets of the data.

Run from the repo root, after `python -m src.final_predictions`:
    python -m src.slices                  # validation years (2023-2024)
    python -m src.slices --split test     # the 2025 test year: run ONCE, at the very end
    python -m src.slices --quick          # 20 resamples, a fast check

Slices: phase of flight, species size, FAA region, whether the aircraft information (AC_MASS) is filled in,
whether the species is identified, and the evaluation year. For each slice and model it reports the damage rate,
PR-AUC with a 95% bootstrap interval, the lift (PR-AUC divided by the slice's own damage rate), ROC-AUC, and the
average predicted probability divided by the observed damage rate. PR-AUC is only computed for slices with at
least 300 strikes and 20 damaging ones. A slice's PR-AUC cannot be compared directly with another slice's,
because their damage rates differ; compare the lift instead.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src.calibration import NAMES
from src.data_loading import ROOT

RESULTS_DIR = ROOT / "reports" / "results"
FIGURES_DIR = ROOT / "reports" / "figures"
SEED = 42
MIN_N, MIN_POS = 300, 20
VARS = ["Phase of flight", "Species size", "FAA region", "Aircraft information", "Species", "Year"]


def make_slices(df):
    aircraft = np.where(df["AC_MASS"].isna(), "aircraft info blank", "aircraft info filled in")
    species = np.where(df["SPECIES"].astype(str).str.startswith("Unknown"), "species unknown", "species identified")
    return {
        "Phase of flight": df["PHASE_OF_FLIGHT"].astype(object).where(df["PHASE_OF_FLIGHT"].notna(), "(blank)"),
        "Species size": df["SIZE"].astype(object).where(df["SIZE"].notna(), "(blank)"),
        "FAA region": df["FAAREGION"].astype(object).where(df["FAAREGION"].notna(), "(blank)"),
        "Aircraft information": pd.Series(aircraft, index=df.index),
        "Species": pd.Series(species, index=df.index),
        "Year": df["INCIDENT_YEAR"].astype(int).astype(str),
    }


def run(split="validation", boot=200, save=True, tag=""):
    path = RESULTS_DIR / f"predictions_{split}{tag}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run `python -m src.final_predictions` first.")
    df = pd.read_csv(path)
    models = [c[5:] for c in df.columns if c.startswith("prob_")]
    slices = make_slices(df)
    rng = np.random.default_rng(SEED)
    rows = []
    for var in VARS:
        labels = slices[var]
        for value in sorted(labels.unique()):
            mask = (labels == value).to_numpy()
            y = df["y"].to_numpy(dtype=int)[mask]
            n, pos = len(y), int(y.sum())
            base = dict(slice_var=var, slice=value, n=n, damaged=pos, damage_rate=pos / n)
            ok = n >= MIN_N and pos >= MIN_POS and pos < n
            P = {m: df[f"prob_{m}"].to_numpy(dtype=float)[mask] for m in models}
            boots = {m: [] for m in models}
            if ok:
                for _ in range(boot):
                    idx = rng.integers(0, n, n)
                    if y[idx].sum() == 0:
                        continue
                    for m in models:
                        boots[m].append(average_precision_score(y[idx], P[m][idx]))
            for m in models:
                r = dict(base, model=NAMES.get(m, m), model_key=m)
                r["mean_pred_over_observed"] = float(P[m].mean() / y.mean()) if pos else np.nan
                if ok:
                    ap = float(average_precision_score(y, P[m]))
                    r.update(pr_auc=ap, pr_lo=float(np.percentile(boots[m], 2.5)), pr_hi=float(np.percentile(boots[m], 97.5)),
                             lift=ap / (pos / n), roc_auc=float(roc_auc_score(y, P[m])))
                else:
                    r.update(pr_auc=np.nan, pr_lo=np.nan, pr_hi=np.nan, lift=np.nan, roc_auc=np.nan)
                rows.append(r)
    table = pd.DataFrame(rows)

    if save:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        table.to_csv(RESULTS_DIR / f"slices_{split}{tag}.csv", index=False)
    return table


def plot_slices(table, model_key, split, path):
    t = table[(table.model_key == model_key) & table.pr_auc.notna()]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    for ax, var in zip(axes.ravel(), VARS):
        s = t[t.slice_var == var].sort_values("pr_auc").reset_index(drop=True)
        if s.empty:
            ax.axis("off")
            continue
        names = [f"{r['slice']}\nrate {r.damage_rate:.1%}, n = {int(r.n):,}" for _, r in s.iterrows()]
        ax.barh(names, s["pr_auc"], color="#1F3A5F", height=0.6,
                xerr=[s["pr_auc"] - s["pr_lo"], s["pr_hi"] - s["pr_auc"]], error_kw=dict(ecolor="#C0504D", capsize=3, lw=1.2))
        ax.tick_params(axis="y", labelsize=8)
        ax.set_title(var, fontsize=10, loc="left"); ax.set_xlabel("PR-AUC (95% bootstrap interval)")
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle(f"{NAMES.get(model_key, model_key)}: PR-AUC by slice, {split} years (each slice has its own damage rate)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Slice analysis of the final models.")
    parser.add_argument("--split", default="validation", choices=["validation", "test", "forward2026"])
    parser.add_argument("--boot", type=int, default=200)
    parser.add_argument("--model", default="cb", help="Model shown in the detail table and figure.")
    parser.add_argument("--quick", action="store_true", help="20 resamples.")
    parser.add_argument("--tag", default="", help="Suffix of the predictions files to use and of the output files, e.g. _common for the common tuning protocol.")
    args = parser.parse_args()
    if args.split == "test":
        print("NOTE: this scores the 2025 test year. It should be run once, after every modeling decision is final.\n")
    table = run(args.split, 20 if args.quick else args.boot, tag=args.tag)
    key = args.model if args.model in set(table.model_key) else table.model_key.iloc[0]

    print(f"\n=== {NAMES.get(key, key)} by slice ({args.split}); lift = PR-AUC / the slice's damage rate ===")
    cols = ["slice_var", "slice", "n", "damaged", "damage_rate", "pr_auc", "pr_lo", "pr_hi", "lift", "roc_auc", "mean_pred_over_observed"]
    print(table[table.model_key == key][cols].round(3).to_string(index=False))

    print("\n=== PR-AUC by slice and model ===")
    piv = table.pivot_table(index=["slice_var", "slice"], columns="model", values="pr_auc", sort=False)
    print(piv.round(3).to_string())

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_slices(table, key, args.split, FIGURES_DIR / f"slices_pr_auc_{args.split}{args.tag}.png")
    print(f"\nSaved results to {RESULTS_DIR} and figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()