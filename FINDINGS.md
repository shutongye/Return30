# Return30 | Temporal evaluation
This is an exploratory extension on the previously examined 2022–24 test period. The endpoint remains any inpatient return in 30 days among synthetic adults surviving 30 days. No claim of real clinical validity. The SQL now exports days to first inpatient return, capped at 30. The event indicator distinguishes a day-30 event from administrative censoring. The original 2,812 rows were reproduced with all previous columns unchanged.

## Reproduce
Install requirements.txt in a Python 3.12 environment, then run `OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python evaluate.py` from this directory. See comparison.csv for all unrounded results. Run train.py and install pgserver as in README.md before running the full unit tests. The original dashboard and logistic API are unchanged in scope. Evaluation does not replace the API model.

## Decision
Retain the original gradient boosting comparison. Its Brier score of 0.08387 was the lowest on 825 later discharges from 521 patients. The 30-day event rate was 15.03% versus mean predicted risk of 11.20%. The near-unit calibration slope does not rule out a shift in mean risk. Among 475 discharges from patients absent from the full training cohort, predictions averaged 8.66% versus 15.37% observed.

| Model | ROC-AUC | Brier ↓ | 95% interval for Brier difference vs original |
|---|---:|---:|---:|
| Original boosting | 0.879 | 0.08387 | reference |
| Short training | 0.876 | 0.08641 | −0.00024 to 0.00555 |
| Intercept update | 0.876 | 0.08743 | −0.00013 to 0.00798 |
| Platt scaling | 0.876 | 0.08768 | −0.00145 to 0.00936 |
| Isotonic | 0.864 | 0.08922 | 0.00198 to 0.00880 |
| Cox | 0.861 | 0.08890 | −0.00659 to 0.01667 |

Original and Cox use 1,958 mature training labels before 2022. Short uses 1,603 mature labels before 2021. Calibration uses 313 separate 2021 observations with 42 returns. Training windows end strictly before the next period after allowing 30 days for outcomes. Platt fitting on boosting log odds is equivalent to two-parameter logistic recalibration. Isotonic fits the same raw scores. Against Short, Brier differences were +0.00102, +0.00127 and +0.00281 respectively. No method improved average loss.

The Cox model assumes proportional hazards with Breslow ties and a common baseline. Only 4 and 10 events occurred by days 7 and 14 respectively in the test period. Early estimates are unstable. The survival extension retains the original exclusions for comparability and does not model competing deaths.

All, Unseen and Matched denote the full test cohort, new-patient subset and short-training comparison. Early compares Cox with a separately fitted binary model per horizon. Low and high use 2,000 paired patient-cluster resamples with frozen models, percentile intervals and discharge-weighted metrics. These intervals omit training variability and are not adjusted for multiple comparisons. Offset is calibration-in-the-large on the logit scale. Slope is fitted with a free intercept. Diagnostic logits use probabilities clipped at 0.000001 and 0.999999.
