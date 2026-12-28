from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_URL = "https://raw.githubusercontent.com/campusx-official/100-days-of-machine-learning/main/day38-missing-indicator/train.csv"
OUTPUT_DIR = Path("titanic_analysis")
RANDOM_SEED = 42


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_URL)
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    df["Title"] = df["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
    common_titles = {"Mr", "Mrs", "Miss", "Master"}
    df["Title"] = df["Title"].where(df["Title"].isin(common_titles), "Other")
    return df


def print_quality_report(df: pd.DataFrame) -> str:
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    duplicate_rows = int(df.duplicated().sum())
    lines = [
        "# Titanic Survival Analysis",
        "",
        "## 1. Data Objectives & Problem Framing",
        "",
        "Objective: predict passenger survival and identify factors associated with survival.",
        "",
        "| KPI | Definition | Guardrail |",
        "|---|---|---|",
        "| Primary | 5-fold cross-validation ROC AUC | > 0.75 |",
        "| Secondary | Accuracy and average precision | Avoid low recall for survivors |",
        "| Guardrail | Holdout Brier score | No worse than baseline |",
        "",
        "Assumption: this is a one-time descriptive/predictive study, not a causal estimate of evacuation policy.",
        "",
        "## 2. Data Collection & Acquisition",
        "",
        f"- Source: [{DATA_URL}]({DATA_URL})",
        f"- Rows: {len(df):,}",
        f"- Columns: {len(df.columns)}",
        "- Granularity: one row per passenger",
        "- Target: `Survived` (1 = survived, 0 = did not survive)",
        "",
        "## 3. Data Cleaning & Quality Assurance",
        "",
        "| Column | Missing | Missing % | Rule applied |",
        "|---|---:|---:|---|",
    ]
    for column, count in missing.items():
        pct = 100 * count / len(df)
        if column in {"Age", "Fare"}:
            rule = "Median imputation with missing indicator"
        elif column in {"Cabin"}:
            rule = "Not modeled; largely missing"
        elif column in {"Embarked"}:
            rule = "Most-frequent imputation"
        else:
            rule = "Missing-value review"
        lines.append(f"| {column} | {count:,} | {pct:.1f}% | {rule} |")
    lines.extend([
        "",
        f"- Duplicate rows: {duplicate_rows:,}",
        "- Cleaning impact: derived `FamilySize`, `IsAlone`, and `Title`; no passenger rows were removed.",
        "- PII caution: names and ticket identifiers are identifying fields and should not be exported in an operational report.",
        "",
    ])
    return "\n".join(lines)


def build_pipeline(model):
    numeric_features = ["Pclass", "Age", "SibSp", "Parch", "Fare", "FamilySize", "IsAlone"]
    categorical_features = ["Sex", "Embarked", "Title"]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features),
    ])
    return Pipeline([("preprocessor", preprocessor), ("model", model)])


def run_analysis(df: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    X = df.drop(columns=["Survived", "PassengerId", "Name", "Ticket", "Cabin"])
    y = df["Survived"]
    X_train, X_holdout, y_train, y_holdout = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_SEED
    )

    models = {
        "Baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_SEED),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=RANDOM_SEED, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_SEED),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    rows = []
    fitted = {}
    for name, model in models.items():
        pipeline = build_pipeline(model)
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring={
                "roc_auc": "roc_auc",
                "accuracy": "accuracy",
                "average_precision": "average_precision",
            },
        )
        pipeline.fit(X_train, y_train)
        fitted[name] = pipeline
        holdout_prob = pipeline.predict_proba(X_holdout)[:, 1]
        holdout_pred = pipeline.predict(X_holdout)
        rows.append({
            "Model": name,
            "CV ROC AUC": scores["test_roc_auc"].mean(),
            "CV Accuracy": scores["test_accuracy"].mean(),
            "CV Average Precision": scores["test_average_precision"].mean(),
            "Holdout ROC AUC": roc_auc_score(y_holdout, holdout_prob),
            "Holdout Accuracy": accuracy_score(y_holdout, holdout_pred),
            "Holdout Brier": brier_score_loss(y_holdout, holdout_prob),
        })

    results = pd.DataFrame(rows).sort_values("CV ROC AUC", ascending=False)
    best_name = results.iloc[0]["Model"]
    best = fitted[best_name]
    holdout_prob = best.predict_proba(X_holdout)[:, 1]
    holdout_pred = best.predict(X_holdout)

    report = [
        "## 4. Exploratory Data Analysis",
        "",
        f"- Overall survival rate: {100 * y.mean():.1f}% ({int(y.sum()):,} of {len(y):,} passengers)",
        f"- Female survival rate: {100 * df.loc[df['Sex'] == 'female', 'Survived'].mean():.1f}%",
        f"- Male survival rate: {100 * df.loc[df['Sex'] == 'male', 'Survived'].mean():.1f}%",
        "",
        "### Survival by passenger class",
        "",
        df.groupby("Pclass")["Survived"].agg(["count", "sum", "mean"]).rename(columns={"count": "Passengers", "sum": "Survivors", "mean": "Survival rate"}).assign(
            **{"Survival rate": lambda x: x["Survival rate"].round(3)}
        ).to_markdown(),
        "",
        "## 5. Data Transformation & Feature Engineering",
        "",
        "- Numeric features median-imputed and standardized.",
        "- Categorical features most-frequent-imputed and one-hot encoded.",
        "- Missing indicators were retained for numeric features.",
        "- Engineered features: `FamilySize`, `IsAlone`, and normalized passenger title.",
        "- Leakage prevention: all preprocessing is inside cross-validation folds and the holdout set was untouched until final evaluation.",
        "",
        "## 6. Data Modeling & Statistical Analysis",
        "",
        results.round(4).to_markdown(index=False),
        "",
        f"Selected model: **{best_name}**, based on mean 5-fold cross-validation ROC AUC.",
        "",
        f"- Holdout ROC AUC: {roc_auc_score(y_holdout, holdout_prob):.4f}",
        f"- Holdout accuracy: {accuracy_score(y_holdout, holdout_pred):.4f}",
        f"- Holdout average precision: {average_precision_score(y_holdout, holdout_prob):.4f}",
        f"- Holdout Brier score: {brier_score_loss(y_holdout, holdout_prob):.4f}",
        "",
        "### Holdout confusion matrix",
        "",
        pd.DataFrame(
            confusion_matrix(y_holdout, holdout_pred),
            index=["Actual 0", "Actual 1"],
            columns=["Predicted 0", "Predicted 1"],
        ).to_markdown(),
        "",
        "## 7. Interpretation & Insights",
        "",
        "- The dataset shows a strong sex and passenger-class pattern; these are associations in historical data, not causal effects.",
        "- Performance should be judged against the majority baseline, not as a production-ready decision system.",
        "- A small holdout and historical selection bias limit generalization.",
        "",
        "## 8. Visualization & Communication",
        "",
        "Charts saved in `titanic_analysis/`: survival by sex, class, and age distribution.",
        "",
        "## 9. Actionable Recommendations",
        "",
        "| Priority | Action | Expected impact | Effort | Owner | Timeline |",
        "|---|---|---|---|---|---|",
        "| 1 | Use this baseline to compare future survival models, not for real-world decisions | Establish a reproducible benchmark | Low | Data team | 1 week |",
        "| 2 | Validate on a genuinely independent passenger population | Reduce overfit/generalization risk | Medium | Analytics lead | 2-4 weeks |",
        "| 3 | Collect richer operational predictors and inspect representation bias | Improve insight reliability | High | Product/data governance | 1 quarter |",
        "",
        "## 10. Evaluation & Feedback Loop",
        "",
        "- Monitor holdout AUC, average precision, accuracy, and Brier score as new labels arrive.",
        "- Alert if any metric drops by 5 percentage points or a feature's missingness changes by more than 10 percentage points.",
        "- Run a monthly retraining/evaluation review and quarterly bias audit.",
        "",
        "## 11. Automation & Reporting",
        "",
        "- This script provides a reproducible baseline pipeline; schedule it as a weekly or monthly batch job.",
        "- Add run logging, schema checks, missing-value tests, and model artifact registration.",
        "- Publish an executive summary and a technical appendix; retain holdout predictions for calibration checks.",
        "",
        "**Next Steps & Open Questions**",
        "",
        "- Confirm whether the intended objective is prediction, explanatory analysis, or missing-data treatment.",
        "- Confirm the target population and whether an independent test dataset is available.",
        "- Confirm whether fairness or privacy constraints apply to the modeled features.",
    ]
    return "\n".join(report), results


def make_visualizations(df: pd.DataFrame) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=df, x="Sex", y="Survived", errorbar=("ci", 95), ax=ax)
    ax.set_title("Survival rate by sex")
    ax.set_ylabel("Survival rate")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "survival_by_sex.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=df, x="Pclass", y="Survived", errorbar=("ci", 95), ax=ax)
    ax.set_title("Survival rate by passenger class")
    ax.set_ylabel("Survival rate")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "survival_by_class.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(data=df, x="Age", hue="Survived", bins=20, kde=True, ax=ax)
    ax.set_title("Age distribution by survival outcome")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "age_by_survival.png", dpi=150)
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_data()
    quality_and_analysis, results = run_analysis(df)
    report = print_quality_report(df) + "\n" + quality_and_analysis
    (OUTPUT_DIR / "analysis_report.md").write_text(report, encoding="utf-8")
    results.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)
    df.to_csv(OUTPUT_DIR / "cleaned_titanic.csv", index=False)
    make_visualizations(df)
    print(report)


if __name__ == "__main__":
    main()
