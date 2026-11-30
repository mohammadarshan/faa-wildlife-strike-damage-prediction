# Predicting Damaging Aircraft Wildlife Strikes

CS 6140 Machine Learning, Final Group Project (Fall 2026)

Team: Mohammad Arshan Shaikh, Jay Alexander Rodriguez

## Goal
Predict whether an aircraft-wildlife strike damages the aircraft, using only information available at or before impact, with a cost-sensitive evaluation. Models: logistic regression, random forest, gradient boosting (XGBoost, LightGBM, CatBoost) and a neural network.

Research questions
1. **Model comparison:** how well can damage be predicted, and do boosted trees and a neural network beat a regularized logistic regression and a random forest on PR-AUC?
2. **Drivers:** which pre-impact factors drive damage risk (SHAP, permutation importance), and do they differ by phase of flight or species size?
3. **Cost-sensitive decisions:** if a missed damaging strike costs 3 to 10 times a false alarm, where should the decision threshold sit, and are the probabilities calibrated well enough to use it?

## Data
FAA National Wildlife Strike Database: https://wildlife.faa.gov/home (field list: https://wildlife.faa.gov/assets/fieldlist.pdf).
Download the Excel file and save it as `data/raw/Public.xlsx`. Raw and processed data are not committed. Our file has 359,495 strike records and 102 columns (1990 to 2026); 22,323 strikes (6.21%) damaged the aircraft.

## Evaluation protocol
- **Time-aware split:** train 2014-2022, validation 2023-2024, test 2025. The years 1990-2013 (a different reporting regime) and the partial year 2026 are excluded from the main split.
- Everything that learns from data (imputation, encoding, scaling, models) is fitted on train only. Hyperparameters are tuned and models compared on validation. The test year is used once, at the end.
- Main metric: PR-AUC (a model with no skill scores the damage rate, about 0.037 on validation). We also report ROC-AUC, recall at fixed precision, F1, Brier score and calibration curves.

## Structure
```
data/             raw and processed data (ignored by git)
src/              all code, run as modules from the repo root: python -m src.<name>
reports/figures/  charts used in the report
reports/results/  result tables and tuned settings (the CSVs are ignored by git)
```

| Module | What it does |
|---|---|
| `data_loading.py`, `run_audit.py` | Load the FAA file, build the target (`INDICATED_DAMAGE`), leakage audit (30 of 102 columns kept) |
| `eda.py` | Exploratory analysis: damage rate by year, species size, phase of flight, missing values |
| `splits.py` | Time-aware train/validation/test splits (plus all-years and random splits for comparison) |
| `preprocessing.py` | Preprocessing pipeline with and without missing-value indicators |
| `evaluation.py` | Shared metrics and plots |
| `baselines.py` | Majority-class and one-feature (species size) baselines |
| `classical.py`, `classical_tuning.py` | Logistic regression and random forest, and a small validation-scored search |
| `boosting.py`, `boosting_tuning.py` | XGBoost, LightGBM, CatBoost, and their Optuna tuning |
| `neural.py` | Neural network (MLP with embeddings for the categorical columns) |
| `explainability.py` | SHAP and permutation importance |
| `cost_thresholds.py` | Cost-sensitive threshold curves for cost ratios 3:1 to 10:1 |
| `final_predictions.py` | Fit the final models and save their predicted probabilities |
| `calibration.py` | Recalibrate the probabilities on validation (shift, Platt, isotonic) |
| `bootstrap_compare.py` | Model comparison with bootstrap intervals and paired differences |
| `slices.py` | Slice analysis by phase of flight, species size, region and more |
| `shap_groups.py` | Grouped SHAP and permutation importance, overall and by slice |
| `test_evaluation.py` | One-time evaluation on the 2025 test year (calibration and cost-sensitive thresholds) |

## Setup
Python 3.11 or newer.
```
python -m venv .venv
.venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```
The first run converts the Excel file to a cached parquet file and takes a few minutes.

## Reproducing the results
Run from the repo root, in this order (approximate run times on a laptop CPU):
```
python -m src.run_audit            # leakage audit and target
python -m src.eda                  # EDA tables and figures
python -m src.splits               # split sizes and baselines
python -m src.boosting             # baselines + first boosting runs (about 6 min)
python -m src.classical            # logistic regression and random forest (about 5 min)
python -m src.classical_tuning     # small search for both (about 15 min)
python -m src.boosting_tuning --n-trials 30 --timeout 3600   # Optuna tuning (up to 1-2 h)
python -m src.neural --tune        # neural network (about 10 min)
python -m src.explainability       # SHAP and permutation importance
python -m src.cost_thresholds      # cost-sensitive thresholds
python -m src.final_predictions    # final models' probabilities (about 10 min)
python -m src.calibration          # calibration on validation
python -m src.bootstrap_compare    # model comparison with intervals
python -m src.slices               # slice analysis
python -m src.shap_groups          # grouped SHAP and permutation importance
python -m src.final_predictions --include-test   # ONCE, at the very end
python -m src.test_evaluation      # ONCE, at the very end
```
Result file names do not include the split scheme, so running a script with `--scheme all_years` or `--scheme random` overwrites the main-split results. Copy `reports/results/` and `reports/figures/` first.

## Results so far (validation 2023-2024, no-skill PR-AUC = 0.037)
| Model | PR-AUC | Tuning |
|---|---|---|
| One-feature rule (species size) | 0.130 | none |
| Logistic regression | 0.332 | 9 configs |
| Random forest | 0.393 | 6 configs |
| Neural network | 0.392 (mean of 3 seeds, std 0.005) | 5 configs |
| XGBoost | 0.411 | 30 trials |
| LightGBM | 0.412 | 30 trials |
| CatBoost (native categoricals) | 0.419 | 17 trials |

Boosted trees lead by about 0.02 to 0.03; the random forest and the neural network tie. These validation scores are slightly optimistic, because models were tuned and stopped early on the same years. The 2025 test evaluation, calibrated thresholds and slice analysis are still to come.

## Notes on the data
- Reporting is voluntary, and the damage rate fell from 17.5% (1990) to 3.7% (2025) as yearly reports grew 11.5 times, so the data describes reported strikes and models estimate the probability of damage given a report.
- Blank fields go with much lower damage rates, which may reflect how thoroughly a report was filed. Every model is also run without missing-value indicators.

## Status
Work in progress: calibration, slice analysis, final test evaluation and the final report.