# Model 3: Decision Tree & Random Forest (Anh)

Script: [tree_models.py](tree_models.py) · Outputs: [results/tree_models/](results/tree_models/)

The tree models are set up to line up with the logistic regression (`fit_logistic.py`):

- They use the same variables as LR Model 2a and Model 2b.
- They are trained on 2024 and tested on all of 2025.
- Precision, recall, and F1 use the same rule: flag the top 10% of predicted risk.
- The output files use the same names and columns.

Because of this, the LR and tree results can be merged into one table and one ROC plot.

## How to run

```
python tree_models.py                       # main run, ~1 hour on 6 cores
python tree_models.py --quick               # small samples, ~2 min, for checking the code
python tree_models.py --features extended   # 22-variable secondary model
```

Needs `clean/natality_2024.parquet` and `clean/natality_2025.parquet` (made by `clean_data.py`; non-US residents excluded, following NCHS convention).

## Design

| Split | Data | Used for |
|---|---|---|
| valid | 300,000 random 2024 births | choosing hyper-parameters and the top-10% risk cut-off |
| train | the other 3,212,780 2024 births | fitting the final models (tuning uses an 800,000 subsample) |
| test | all 3,499,406 2025 births | temporal validation, used once at the end |

### Models

| Model | Variables | Purpose |
|---|---|---|
| **2a (pre-pregnancy)** | the 13 variables of LR Model 2a: age, BMI, height, race/Hispanic origin, education, smoked before pregnancy, pre-pregnancy hypertension, pre-pregnancy diabetes, prior preterm birth, prior cesarean, infertility treatment, first birth, prior terminations | **Main model.** Same variables as the LR, so differences in performance come from the algorithm (H5). |
| **2b (+ prenatal care)** | 2a + month prenatal care began (none / first / second / third trimester / unknown, same levels as the LR) | Same as LR 2b. Partly truncated by the outcome: a pregnancy that ends at 30 weeks cannot start care in month 8. |
| **2a + PREVIS** | 2a + total prenatal visits | Leakage experiment (H6). Longer pregnancies have more visits. |

The variables are the same as in the LR, but the encoding differs:

- **Age and BMI stay continuous.** The LR has to bin them because it fits straight lines; a tree finds the U and J shapes by itself.
- **Missing values stay NaN.** scikit-learn ≥ 1.4 trees split on missingness directly, which plays the role of the LR's median fill and missing-indicator columns.
- **Education is one ordered column.** The LR uses one-hot categories.

### Tuning

The setting with the best ROC-AUC on the 2024 validation set is kept, then refit on all of train:

- Decision tree: max_depth ∈ {4, 6, 8, 10, 14} × min_samples_leaf ∈ {100, 500}
- Random forest (100 trees): max_depth ∈ {10, 16, None} × min_samples_leaf ∈ {50, 200}

The final forest uses 300 trees, max_features = sqrt, and max_samples = 0.5. The chosen settings are in `tuning.json`.

### Threshold

The cut-off is the 90th percentile of predicted risk on the held-out 2024 validation set, so the top 10% of mothers are flagged. The same cut-off is then applied to 2025. The LR takes its percentile on its own training rows. For a forest that would be biased, because its predictions on its own training data are over-confident.

## Results (2025 test set, n = 3,499,406, preterm rate 8.8%)

| Model | ROC-AUC | PR-AUC | Brier | Precision | Recall | F1 | AUC 2024 valid → 2025 |
|---|---|---|---|---|---|---|---|
| Decision tree 2a | 0.649 | 0.176 | 0.0773 | 0.214 | 0.255 | 0.233 | 0.643 → 0.649 |
| **Random forest 2a** | **0.656** | **0.182** | **0.0770** | 0.218 | 0.259 | 0.237 | 0.650 → 0.656 |
| Decision tree 2b | 0.658 | 0.185 | 0.0768 | 0.229 | 0.266 | 0.246 | 0.653 → 0.658 |
| Random forest 2b | 0.665 | 0.191 | 0.0766 | 0.232 | 0.270 | 0.250 | 0.659 → 0.665 |
| Decision tree 2a + PREVIS | 0.739 | 0.240 | 0.0738 | 0.273 | 0.313 | 0.292 | 0.737 → 0.739 |
| Random forest 2a + PREVIS | 0.745 | 0.248 | 0.0735 | 0.280 | 0.321 | 0.299 | 0.742 → 0.745 |

For reference, a random model has ROC-AUC = 0.5 and PR-AUC ≈ 0.088 (the preterm rate).

### H5: model complexity

- **Forest vs single tree:** with identical variables, the random forest beats a single tree by only 0.007 AUC.
- **Trees vs logistic regression:** compare RF 2a with LR 2a in `results/model_performance.csv` once the LR has been rerun on the repo's parquet files.
- **Age-only baseline:** use LR Model 1b (age categories) from the LR script.
- **Across years:** no model loses performance from 2024 to 2025. 2025 is in fact slightly higher, so the models generalise across years.

### Risk stratification (RF 2a, from `risk_deciles_2025.csv`)

Mothers in the highest tenth of predicted risk delivered preterm 22.2% of the time, compared with 3.7% in the lowest tenth, which is about 6 times higher. Predicted and observed rates agree within about 0.5 percentage points in every tenth, so the model is well calibrated. This is a real signal, but it is far from reliable prediction for an individual mother.

### H6: leakage

- **PREVIS:** adding total prenatal visits raises ROC-AUC by about **0.09** and PR-AUC by about **35%** for both algorithms. This is an inflated "improvement", because longer pregnancies have more visits.
- **Prenatal care timing (2b):** adds about 0.01, and part of that comes from the same truncation effect.

### Most important features (RF 2a)

Ranked by permutation importance, i.e. the drop in 2025 ROC-AUC when the feature is shuffled:

1. prior_preterm
2. first_baby
3. bmi
4. hypertension_prepreg
5. education
6. mother_age
7. prior_cesarean
8. diabetes_prepreg

## Secondary analysis: extended 22-variable model

Folder: [results/tree_models_extended/](results/tree_models_extended/)

This model adds married, smoked_during, cigs_before, prior_births, prior_deaths, months_since_last_birth, prenatal_first_tri, no_prenatal_care, and an engineered **risk_count** (the number of 6 established risk factors present: age < 20 or ≥ 35, BMI ≥ 30, smoking before pregnancy, pre-pregnancy hypertension, pre-pregnancy diabetes, prior preterm birth).

Preterm rate rises steadily with risk_count:

| risk_count | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Preterm rate | 6.6% | 9.0% | 14.3% | 24.1% | 35.2% |

**Result:** random forest ROC-AUC on 2025 = 0.672, compared with 0.656 for the 2a variables, so the extra variables add about 0.016.

Three of these variables are borderline. They are partly shortened when a pregnancy ends early:

- months_since_last_birth is measured up to *this* birth date.
- no_prenatal_care is more likely when there was less time to start care.
- smoked_during includes 3rd-trimester smoking.

Dropping or replacing all three lowers AUC by about 0.01.

These results were produced by an earlier version of the script, saved as `tree_models_used.py` in that folder. That version trained on an 800k sample and used a max-F1 threshold, so only its ROC-AUC and PR-AUC are directly comparable with the main table.

## Output files (results/tree_models/)

| File | Contents |
|---|---|
| `model_performance.csv` | Same columns as the LR's file: ROC-AUC, PR-AUC, Brier, precision, recall, F1, threshold, and base rate for 2024 valid and 2025 test |
| `roc_curves_2025.csv` | ROC points (same format as the LR), for one combined ROC figure |
| `risk_deciles_2025.csv` | Observed vs predicted preterm rate by tenth of predicted risk |
| `leakage_h6.csv` | H6 table: AUC with and without PREVIS |
| `tuning.json` | Validation AUC for every hyper-parameter setting tried |
| `feature_importance_rf.csv` / `.png` | Permutation and impurity importance for RF 2a |
| `roc_pr_curves.png` | ROC and precision-recall curves on 2025 for all six tree models |
| `decision_tree_depth3.png` | A readable depth-3 tree on the 2a variables, for the slides |
| `run_log.txt` | Full console log of the run |
