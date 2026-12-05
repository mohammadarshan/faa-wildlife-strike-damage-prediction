"""Model comparison with bootstrap confidence intervals and paired differences.

Run from the repo root, after `python -m src.final_predictions`:
    python -m src.bootstrap_compare                  # validation years (2023-2024)
    python -m src.bootstrap_compare --split test     # the 2025 test year: run ONCE, at the very end
    python -m src.bootstrap_compare --quick          # 100 resamples, a fast check

Each resample draws strikes with replacement, and every model is scored on the SAME resample, so the differences
between models are paired. The intervals describe how much a score moves with the particular strikes in the
evaluation period; they do not include the run-to-run variation from refitting a model (for the neural network
that was about 0.005 PR-AUC).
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


def interval(a):
    return float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))


def run(split="validation", boot=1000, ref="cb", save=True, tag=""):
    path = RESULTS_DIR / f"predictions_{split}{tag}.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}. Run `python -m src.final_predictions` first.")
    df = pd.read_csv(path)
    y = df["y"].to_numpy(dtype=int)
    models = [c[5:] for c in df.columns if c.startswith("prob_")]
    P = {m: df[f"prob_{m}"].to_numpy(dtype=float) for m in models}
    ref = ref if ref in models else models[0]
    n = len(y)
    print(f"{split}: {n:,} strikes, {int(y.sum())} damaging ({y.mean():.4f}); {boot} resamples; reference model {NAMES.get(ref, ref)}")

    rng = np.random.default_rng(SEED)
    ap = {m: np.empty(boot) for m in models}
    roc = {m: np.empty(boot) for m in models}
    brier = {m: np.empty(boot) for m in models}
    for b in range(boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        for m in models:
            pb = P[m][idx]
            ap[m][b] = average_precision_score(yb, pb)
            roc[m][b] = roc_auc_score(yb, pb)
            brier[m][b] = np.mean((pb - yb) ** 2)

    rows = []
    for m in models:
        lo, hi = interval(ap[m])
        rlo, rhi = interval(roc[m])
        blo, bhi = interval(brier[m])
        diff = ap[m] - ap[ref]
        dlo, dhi = interval(diff)
        rows.append(dict(
            model=NAMES.get(m, m),
            pr_auc=float(average_precision_score(y, P[m])), pr_auc_lo=lo, pr_auc_hi=hi,
            roc_auc=float(roc_auc_score(y, P[m])), roc_auc_lo=rlo, roc_auc_hi=rhi,
            brier=float(np.mean((P[m] - y) ** 2)), brier_lo=blo, brier_hi=bhi,
            diff_vs_ref=float(diff.mean()), diff_lo=dlo, diff_hi=dhi,
            share_better_than_ref=float((diff > 0).mean()),
        ))
    table = pd.DataFrame(rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)

    if save:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        table.to_csv(RESULTS_DIR / f"model_comparison_{split}{tag}_vs_{ref}.csv", index=False)
        fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(table) + 1.8))
        t = table.iloc[::-1].reset_index(drop=True)
        ax.errorbar(t["pr_auc"], np.arange(len(t)), xerr=[t["pr_auc"] - t["pr_auc_lo"], t["pr_auc_hi"] - t["pr_auc"]],
                    fmt="o", color="#1F3A5F", capsize=3)
        ax.set_yticks(np.arange(len(t))); ax.set_yticklabels(t["model"])
        ax.axvline(float(y.mean()), color="#C0504D", linestyle="--", linewidth=1, label=f"no skill ({y.mean():.3f})")
        ax.set_xlabel("PR-AUC with 95% bootstrap interval")
        ax.set_title(f"Model comparison on the {split} years", fontsize=11, loc="left")
        ax.grid(axis="x", alpha=0.3); ax.legend(frameon=False, fontsize=8, loc="lower right")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"pr_auc_ci_{split}{tag}.png", dpi=150)
        plt.close(fig)
    return table, NAMES.get(ref, ref)


def main():
    parser = argparse.ArgumentParser(description="Bootstrap intervals and paired differences between models.")
    parser.add_argument("--split", default="validation", choices=["validation", "test", "forward2026"])
    parser.add_argument("--boot", type=int, default=1000)
    parser.add_argument("--ref", default="cb", help="Reference model for the paired differences.")
    parser.add_argument("--quick", action="store_true", help="100 resamples.")
    parser.add_argument("--tag", default="", help="Suffix of the predictions files to use and of the output files, e.g. _common for the common tuning protocol.")
    args = parser.parse_args()
    if args.split == "test":
        print("NOTE: this scores the 2025 test year. It should be run once, after every modeling decision is final.\n")
    table, ref_name = run(args.split, 100 if args.quick else args.boot, args.ref, tag=args.tag)

    print(f"\n=== Model comparison ({args.split}), 95% bootstrap intervals; differences are model minus {ref_name} ===")
    cols = ["model", "pr_auc", "pr_auc_lo", "pr_auc_hi", "roc_auc", "brier", "diff_vs_ref", "diff_lo", "diff_hi", "share_better_than_ref"]
    print(table[cols].round(4).to_string(index=False))
    print("\nA difference is distinguishable from zero only when its interval excludes 0.")


if __name__ == "__main__":
    main()