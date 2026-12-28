# Titanic Survival Analysis

## 1. Data Objectives & Problem Framing

Objective: predict passenger survival and identify factors associated with survival.

| KPI | Definition | Guardrail |
|---|---|---|
| Primary | 5-fold cross-validation ROC AUC | > 0.75 |
| Secondary | Accuracy and average precision | Avoid low recall for survivors |
| Guardrail | Holdout Brier score | No worse than baseline |

Assumption: this is a one-time descriptive/predictive study, not a causal estimate of evacuation policy.

## 2. Data Collection & Acquisition

- Source: [https://raw.githubusercontent.com/campusx-official/100-days-of-machine-learning/main/day38-missing-indicator/train.csv](https://raw.githubusercontent.com/campusx-official/100-days-of-machine-learning/main/day38-missing-indicator/train.csv)
- Rows: 891
- Columns: 15
- Granularity: one row per passenger
- Target: `Survived` (1 = survived, 0 = did not survive)

## 3. Data Cleaning & Quality Assurance

| Column | Missing | Missing % | Rule applied |
|---|---:|---:|---|
| Cabin | 687 | 77.1% | Not modeled; largely missing |
| Age | 177 | 19.9% | Median imputation with missing indicator |
| Embarked | 2 | 0.2% | Most-frequent imputation |

- Duplicate rows: 0
- Cleaning impact: derived `FamilySize`, `IsAlone`, and `Title`; no passenger rows were removed.
- PII caution: names and ticket identifiers are identifying fields and should not be exported in an operational report.

## 4. Exploratory Data Analysis

- Overall survival rate: 38.4% (342 of 891 passengers)
- Female survival rate: 74.2%
- Male survival rate: 18.9%

### Survival by passenger class

|   Pclass |   Passengers |   Survivors |   Survival rate |
|---------:|-------------:|------------:|----------------:|
|        1 |          216 |         136 |           0.63  |
|        2 |          184 |          87 |           0.473 |
|        3 |          491 |         119 |           0.242 |

## 5. Data Transformation & Feature Engineering

- Numeric features median-imputed and standardized.
- Categorical features most-frequent-imputed and one-hot encoded.
- Missing indicators were retained for numeric features.
- Engineered features: `FamilySize`, `IsAlone`, and normalized passenger title.
- Leakage prevention: all preprocessing is inside cross-validation folds and the holdout set was untouched until final evaluation.

## 6. Data Modeling & Statistical Analysis

| Model               |   CV ROC AUC |   CV Accuracy |   CV Average Precision |   Holdout ROC AUC |   Holdout Accuracy |   Holdout Brier |
|:--------------------|-------------:|--------------:|-----------------------:|------------------:|-------------------:|----------------:|
| Gradient Boosting   |       0.8922 |        0.8104 |                 0.862  |            0.8493 |             0.8212 |          0.1376 |
| Random Forest       |       0.8818 |        0.8217 |                 0.8627 |            0.8569 |             0.8212 |          0.1353 |
| Logistic Regression |       0.8667 |        0.8203 |                 0.852  |            0.8805 |             0.8436 |          0.1251 |
| Baseline            |       0.5    |        0.6166 |                 0.3834 |            0.5    |             0.6145 |          0.3855 |

Selected model: **Gradient Boosting**, based on mean 5-fold cross-validation ROC AUC.

- Holdout ROC AUC: 0.8493
- Holdout accuracy: 0.8212
- Holdout average precision: 0.7980
- Holdout Brier score: 0.1376

### Holdout confusion matrix

|          |   Predicted 0 |   Predicted 1 |
|:---------|--------------:|--------------:|
| Actual 0 |           100 |            10 |
| Actual 1 |            22 |            47 |

## 7. Interpretation & Insights

- The dataset shows a strong sex and passenger-class pattern; these are associations in historical data, not causal effects.
- Performance should be judged against the majority baseline, not as a production-ready decision system.
- A small holdout and historical selection bias limit generalization.

## 8. Visualization & Communication

Charts saved in `titanic_analysis/`: survival by sex, class, and age distribution.

## 9. Actionable Recommendations

| Priority | Action | Expected impact | Effort | Owner | Timeline |
|---|---|---|---|---|---|
| 1 | Use this baseline to compare future survival models, not for real-world decisions | Establish a reproducible benchmark | Low | Data team | 1 week |
| 2 | Validate on a genuinely independent passenger population | Reduce overfit/generalization risk | Medium | Analytics lead | 2-4 weeks |
| 3 | Collect richer operational predictors and inspect representation bias | Improve insight reliability | High | Product/data governance | 1 quarter |

## 10. Evaluation & Feedback Loop

- Monitor holdout AUC, average precision, accuracy, and Brier score as new labels arrive.
- Alert if any metric drops by 5 percentage points or a feature's missingness changes by more than 10 percentage points.
- Run a monthly retraining/evaluation review and quarterly bias audit.

## 11. Automation & Reporting

- This script provides a reproducible baseline pipeline; schedule it as a weekly or monthly batch job.
- Add run logging, schema checks, missing-value tests, and model artifact registration.
- Publish an executive summary and a technical appendix; retain holdout predictions for calibration checks.

**Next Steps & Open Questions**

- Confirm whether the intended objective is prediction, explanatory analysis, or missing-data treatment.
- Confirm the target population and whether an independent test dataset is available.
- Confirm whether fairness or privacy constraints apply to the modeled features.