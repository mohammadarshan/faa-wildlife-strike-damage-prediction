# Predicting Damaging Aircraft Wildlife Strikes

CS 6140 Machine Learning, Final Group Project (Fall 2026)

Team: Mohammad Arshan Shaikh, Jay Alexander Rodriguez

## Goal
Predict whether a reported aircraft-wildlife strike damages the aircraft, with a cost-sensitive evaluation. Models: logistic regression, random forest, gradient boosting (XGBoost, LightGBM, CatBoost) and a neural network.

Research questions
1. **Model comparison:** how well can damage be predicted, and do boosted trees and a neural network beat a regularized logistic regression and a random forest on PR-AUC?
2. **Drivers:** which factors drive damage risk, and do they differ by phase of flight or species size?
3. **Cost-sensitive decisions:** if a missed damaging strike costs 3 to 10 times a false alarm, where should the decision threshold sit, and are the probabilities calibrated well enough to use it?

## Data
FAA National Wildlife Strike Database: https://wildlife.faa.gov/home (field list: https://wildlife.faa.gov/assets/fieldlist.pdf).
Download the Excel file and save it as `data/raw/Public.xlsx`. Raw and processed data are not committed. Our file (accessed November 2026) has 359,495 strike records and 102 columns (1990 to 2026); 22,323 strikes (6.21%) damaged the aircraft. The first run converts the Excel file to a cached parquet file and takes a few minutes.

To check that you have the same file we used: size 158,922,218 bytes, SHA-256 `7fcc2f3ef3adab7735b5546b1d53d6df28434b2153c668809310404d214793ab`. The FAA updates the file, so a later download may differ slightly.

## Evaluation protocol
- **Time-aware split:** train 2014-2022, validation 2023-2024, test 2025. The years 1990-2013 (a different reporting regime) are excluded from the main split. The partial year 2026 (15,932 strikes) is a forward check.
- **One tuning protocol for every model family** (`src/common_tuning.py`): tuning uses only 2014-2022, with two expanding-window folds (fit 2014-2018 and score 2019-2020; fit 2014-2020 and score 2021-2022), 12 random configurations per family, a fixed seed, and no early stopping anywhere (the number of trees and epochs are tuned settings). The best configuration is refitted on 2014-2022 and compared on 2023-2024, which no tuning step has seen. The pre-impact models (no species or size) are tuned independently with the same protocol.
- **Disclosure about 2025:** the test year was first scored on Nov 30 with the earlier models (tuned and early-stopped on the validation years). After the professor's feedback we adopted the common protocol and scored 2025 a second time with the final models. No model, feature or setting was changed in response to the first look. Later reruns added the species-size baseline and calibration diagnostics; no model, feature or setting changed. The checkpoint EDA used all years, including 2025; the EDA code now defaults to 2014-2022.
- Main metric: PR-AUC (a model with no skill scores the damage rate, about 0.037). We also report ROC-AUC, recall at fixed precision, F1, Brier score, calibration, bootstrap intervals and paired differences between models.

## Structure
```
data/             raw and processed data (ignored by git)
src/              all code, run as modules from the repo root: python -m src.<name>
reports/figures/  charts used in the report
reports/results/  tuned settings and summaries (most CSVs are ignored by git)
```

| Module | What it does |
|---|---|
| `data_loading.py`, `run_audit.py` | Load the FAA file, build the target (`INDICATED_DAMAGE`), leakage audit (30 of 102 columns kept) |
| `eda.py` | Exploratory analysis (defaults to the training years 2014-2022) |
| `splits.py`, `preprocessing.py`, `evaluation.py` | Time-aware splits, preprocessing pipeline (with and without missing-value indicators), shared metrics and plots |
| **`common_tuning.py`** | **Final models: one tuning protocol for all six families; also the independently tuned pre-impact feature set (`--drop-wildlife`) and the 2025 / 2026 predictions** |
| `calibration.py` | Recalibration on validation (shift, Platt, isotonic), leave-one-year-out; reliability bands around the decision thresholds |
| `bootstrap_compare.py` | Model comparison with bootstrap intervals and paired differences |
| `slices.py` | Slice analysis by phase of flight, species size, region and more |
| `shap_groups.py` | Grouped SHAP and permutation importance, overall and by slice |
| `test_evaluation.py` | Calibrated scores and cost-sensitive thresholds on 2025 (or the 2026 forward check); species-size baseline |
| `reviewer_experiments.py` | Review-round analyses: controlled encoding comparison, strict complete-record cohort, completeness-propensity quintiles |
| `controlled_benchmark.py` | Controlled 6-family validation benchmark: identical OHE+frequency, out-of-fold target encoding, scaling ablation, and regularization summary (2025 untouched) |
| `export_reproducibility.py` | Writes `reports/results/reproducibility_manifest.json` (data snapshot hash, package versions, seeds, hyperparameters) |
| `baselines.py`, `classical.py`, `classical_tuning.py`, `boosting.py`, `boosting_tuning.py`, `neural.py` | Earlier experiments: baselines, first model runs, and tuning on the validation years (kept for the record) |
| `explainability.py`, `cost_thresholds.py`, `final_predictions.py` | Earlier SHAP, threshold and prediction scripts (validation-tuned models) |
| `professor_feedback.py` | Sensitivity analyses: pre-impact features, reporting completeness, duplicates, frequency-encoding collisions, expanding-window CV |

## Setup
Python 3.11 or newer. Our results were produced with Python 3.14.7 on Windows 11; exact package versions are in `reports/results/reproducibility_manifest.json`.
```
python -m venv .venv
.venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Reproducing the final results
Run from the repo root, in this order (approximate run times on a laptop CPU):
```
python -m src.run_audit                                       # leakage audit and target
python -m src.eda                                             # EDA tables and figures
python -m src.common_tuning                                   # tuning for all six families (about 2 hours)
python -m src.common_tuning --final-only --drop-wildlife      # pre-impact comparison, independent 12-configuration search
python -m src.calibration --tag _common                       # calibration on validation
python -m src.bootstrap_compare --tag _common                 # model comparison (--ref rf for the forest as reference)
python -m src.bootstrap_compare --tag _common_preimpact       # pre-impact paired comparisons
python -m src.slices --tag _common                            # slice analysis
python -m src.shap_groups                                     # grouped SHAP (about 10 minutes)
python -m src.reviewer_experiments                            # encoding ablation, strict cohort, propensity quintiles
python -m src.controlled_benchmark --models lr rf xgb lgb cb  # controlled encoding/scaling benchmark (validation only)
python -m src.controlled_benchmark --models nn                # separate process on macOS (OpenMP/PyTorch)
python -m src.controlled_benchmark --finalize                 # assemble controlled benchmark summary and figure
# Last, once (2025 test year and the 2026 forward check):
python -m src.common_tuning --final-only --include-test --include-forward
python -m src.calibration --tag _common
python -m src.test_evaluation --tag _common
python -m src.bootstrap_compare --split test --tag _common
python -m src.slices --split test --tag _common
python -m src.bootstrap_compare --split forward2026 --tag _common
python -m src.export_reproducibility                          # reproducibility manifest
```
Result file names include the split and the `--tag`, so runs do not overwrite each other.

## Results (PR-AUC; no-skill = damage rate, about 0.037)
| Model | Validation 2023-24 | Test 2025 | Forward 2026 | Validation, pre-impact features (re-tuned) |
|---|---|---|---|---|
| CatBoost (native categoricals) | 0.415 | 0.405 | 0.374 | 0.271 |
| XGBoost | 0.406 | 0.397 | 0.372 | 0.270 |
| LightGBM | 0.405 | 0.396 | 0.371 | 0.277 |
| Random forest | 0.393 | 0.390 | 0.361 | 0.265 |
| Neural network | 0.384 | 0.390 | 0.368 | 0.224 |
| Logistic regression | 0.331 | 0.331 | 0.310 | 0.158 |

- Boosted trees are best and comparable with each other; only CatBoost is clearly ahead of the random forest on 2025. The network ties the forest, and logistic regression is clearly worst.
- Without species and size (pre-impact features), performance drops by about a third but stays about 7 times chance for the tree models; the three boosting models are indistinguishable there.
- Wildlife information is what the model's accuracy depends on most, then aircraft and operator, then flight conditions; weather and time matter little.
- Probabilities are close to calibrated in aggregate (less evenly in the high-probability tail), and the textbook threshold 1/(cost ratio + 1) does as well as a searched one, lowering an assumed misclassification cost by about 25% at 3:1 and 45% at 10:1 against the best no-model policy. These are not demonstrated financial savings.
- Models keep predictive power within strictly complete records and within groups of similar predicted report completeness, but outcome-dependent reporting means we cannot attribute all of it to physical risk.

### Controlled encoding and scaling benchmark (Validation 2023-24, common protocol; 2025 untouched)
| Model family | Shared OHE + Freq (Scaled) | Shared OHE + Freq (Unscaled) | Shared OHE + TargetEnc (Scaled, re-tuned) | Model-idiomatic native |
|---|---|---|---|---|
| CatBoost | 0.396 | 0.396 | 0.409 | **0.415** |
| XGBoost | **0.405** | 0.405 | **0.412** | 0.362 |
| LightGBM | 0.404 | **0.405** | 0.411 | 0.397 |
| Random forest | 0.393 | 0.393 | 0.406 | -- |
| Neural network (MLP) | 0.376 | 0.298 | 0.397 | 0.386 |
| Logistic regression | 0.331 | 0.078 | 0.365 | -- |

- On an identical standardized OHE + frequency matrix, XGBoost (0.405) and LightGBM (0.404) lead CatBoost (0.396). Replacing frequency encoding on the 9 high-cardinality columns with 5-fold out-of-fold smoothed target encoding lifts every family and brings XGBoost (0.412) and LightGBM (0.411) within 0.003-0.004 PR-AUC of CatBoost native (0.415), confirming that CatBoost's margin in the main table is driven by target-aware categorical encoding rather than an algorithm effect.
- Removing feature scaling leaves tree models unchanged (within 0.001 PR-AUC) but severely degrades elastic-net logistic regression (0.331 to 0.078) and the flat MLP (0.376 to 0.298).

## Notes on the data
- Reporting is voluntary and the damage rate fell from 17.5% (1990) to 5.4% (2013) and 4.1-4.6% in 2014-2022 as yearly reports grew, so models estimate the probability of damage given a report.
- Blank fields go with much lower damage rates, which may reflect how thoroughly a report was filed. We tested this directly (`professor_feedback.py`, `reviewer_experiments.py`, and the slice and ablation analyses).