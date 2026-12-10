"""Export complete reproducibility manifest (Reviewer Comment 10).

Run from the repo root:
    .venv/bin/python -m src.export_reproducibility

Writes reports/results/reproducibility_manifest.json with:
- Exact dataset snapshot metadata (byte size, SHA-256 hash, row/col counts, date range, max LUPDATE)
- Python runtime, OS platform, and exact installed versions of all project dependencies
- Git commit & branch metadata
- Seeds, split definitions, and complete selected hyperparameter tables (full & pre-impact)
"""
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path

import pandas as pd

from src.data_loading import PARQUET, RAW_XLSX, ROOT, load_raw, make_target
from src.splits import YEAR_SCHEMES

RESULTS_DIR = ROOT / "reports" / "results"
PACKAGES = [
    "pandas", "numpy", "scikit-learn", "scipy", "xgboost", "lightgbm",
    "catboost", "torch", "optuna", "shap", "matplotlib", "seaborn",
    "pyarrow", "python-calamine", "openpyxl", "joblib",
]


def _sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


def _git_info() -> dict:
    def _run(cmd):
        try:
            return subprocess.check_output(cmd, cwd=ROOT, text=True).strip()
        except Exception:
            return None

    return {
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "commit": _run(["git", "rev-parse", "HEAD"]),
    }


def build_manifest() -> dict:
    df = load_raw()
    y = make_target(df)
    yr = pd.to_numeric(df["INCIDENT_YEAR"], errors="coerce")
    dates = pd.to_datetime(df["INCIDENT_DATE"], errors="coerce")
    lupdate = pd.to_datetime(df["LUPDATE"], errors="coerce") if "LUPDATE" in df.columns else pd.Series(dtype="datetime64[ns]")

    dataset_info = {
        "source_url": "https://wildlife.faa.gov/home",
        "raw_filename": RAW_XLSX.name,
        "raw_exists": RAW_XLSX.exists(),
        "raw_size_bytes": int(RAW_XLSX.stat().st_size) if RAW_XLSX.exists() else None,
        "raw_sha256": _sha256(RAW_XLSX) if RAW_XLSX.exists() else None,
        "parquet_cache": PARQUET.name,
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "damaging_strikes": int(y.sum()),
        "overall_damage_rate": round(float(y.mean()), 6),
        "incident_year_min": int(yr.min()) if yr.notna().any() else None,
        "incident_year_max": int(yr.max()) if yr.notna().any() else None,
        "incident_date_min": str(dates.min().date()) if dates.notna().any() else None,
        "incident_date_max": str(dates.max().date()) if dates.notna().any() else None,
        "max_lupdate": str(lupdate.max().date()) if lupdate.notna().any() else None,
        "split_counts_main": {
            "train_2014_2022": int(yr.between(2014, 2022).sum()),
            "validation_2023_2024": int(yr.between(2023, 2024).sum()),
            "test_2025": int((yr == 2025).sum()),
            "forward_2026": int((yr == 2026).sum()),
        },
    }

    pkg_versions = {}
    for pkg in PACKAGES:
        try:
            pkg_versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pkg_versions[pkg] = None

    hyperparams = {}
    for key, fname in [
        ("common_protocol_full", "common_tuning_best_params.json"),
        ("common_protocol_preimpact", "common_tuning_best_params_preimpact.json"),
        ("earlier_val_tuned_boosting", "boosting_tuning_best_params.json"),
        ("earlier_val_tuned_classical", "classical_tuning_best_params.json"),
    ]:
        p = RESULTS_DIR / fname
        if p.exists():
            hyperparams[key] = json.loads(p.read_text())

    return {
        "git": _git_info(),
        "environment": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
            "packages": pkg_versions,
        },
        "seeds": {
            "global_seed": 42,
            "common_tuning_family_seeds": "42 + family_index + 1 (lr=43, rf=44, xgb=45, lgb=46, cb=47, nn=48)",
        },
        "splits": YEAR_SCHEMES,
        "dataset_snapshot": dataset_info,
        "selected_hyperparameters": hyperparams,
    }


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest()
    out_path = RESULTS_DIR / "reproducibility_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2) + "\n")
    ds = manifest["dataset_snapshot"]
    print(f"Dataset: {ds['raw_filename']} ({ds['raw_size_bytes']:,} bytes, sha256={ds['raw_sha256'][:16]}...)")
    print(f"Rows: {ds['rows']:,} x {ds['columns']} cols | dates {ds['incident_date_min']} to {ds['incident_date_max']} | max LUPDATE {ds['max_lupdate']}")
    print(f"Python: {manifest['environment']['python_version']} | Platform: {manifest['environment']['platform']}")
    print(f"Hyperparameter sets bundled: {list(manifest['selected_hyperparameters'].keys())}")
    print(f"Saved manifest to {out_path}")


if __name__ == "__main__":
    main()
