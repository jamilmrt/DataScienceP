from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Titanic Survival Analysis",
    page_icon="T",
    layout="wide",
)

DATA_DIR = Path("titanic_analysis")
DATA_URL = "https://raw.githubusercontent.com/campusx-official/100-days-of-machine-learning/main/day38-missing-indicator/train.csv"


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_csv(DATA_URL)


@st.cache_data
def load_model_results() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "model_comparison.csv")


df = load_data()
model_results = load_model_results()

survival_rate = df["Survived"].mean()
female_survival = df.loc[df["Sex"] == "female", "Survived"].mean()
male_survival = df.loc[df["Sex"] == "male", "Survived"].mean()

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 2rem;}
    [data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e5e7eb;
        border-radius: 12px;
        padding: 16px;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Titanic Survival Analysis")
st.caption("Historical passenger data | Predictive baseline | 891 passengers")

page = st.sidebar.radio(
    "Explore",
    ["Executive Summary", "Passenger Insights", "Model Performance", "Data Quality"],
)

if page == "Executive Summary":
    st.subheader("Executive Summary")
    st.success(
        "Historical survival patterns are strongly associated with sex and passenger class. "
        "The best cross-validation model reaches 89.2% ROC AUC."
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Overall survival", f"{survival_rate:.1%}")
    col2.metric("Female survival", f"{female_survival:.1%}")
    col3.metric("Male survival", f"{male_survival:.1%}")
    col4.metric("Best CV ROC AUC", f"{model_results['CV ROC AUC'].max():.1%}")

    left, right = st.columns(2)
    with left:
        st.markdown("#### Survival by passenger class")
        class_data = (
            df.groupby("Pclass", as_index=False)["Survived"]
            .mean()
            .rename(columns={"Survived": "Survival rate"})
        )
        chart = (
            alt.Chart(class_data)
            .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
            .encode(
                x=alt.X("Pclass:N", title="Passenger class"),
                y=alt.Y("Survival rate:Q", title="Survival rate", axis=alt.Axis(format="%")),
                tooltip=["Pclass", alt.Tooltip("Survival rate:Q", format=".1%")],
                color=alt.Color("Pclass:N", legend=None),
            )
            .properties(height=320)
        )
        st.altair_chart(chart, use_container_width=True)

    with right:
        st.markdown("#### Recommended next actions")
        st.markdown(
            """
            1. **Benchmark future models** against this reproducible baseline.
            2. **Validate independently** before applying any real-world decision rules.
            3. **Audit representation bias** and collect richer operational predictors.
            """
        )
        st.info(
            "These results describe historical associations. They do not establish causal effects "
            "or justify policy decisions."
        )

elif page == "Passenger Insights":
    st.subheader("Passenger Insights")

    sex_data = (
        df.groupby("Sex", as_index=False)["Survived"]
        .agg(["count", "sum", "mean"])
        if False
        else None
    )

    col1, col2 = st.columns(2)
    with col1:
        sex_chart_data = df.groupby("Sex", as_index=False)["Survived"].mean()
        sex_chart_data["Survived"] = sex_chart_data["Survived"].round(4)
        sex_chart = (
            alt.Chart(sex_chart_data)
            .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
            .encode(
                x=alt.X("Sex:N", title="Sex"),
                y=alt.Y("Survived:Q", title="Survival rate", axis=alt.Axis(format="%")),
                color=alt.Color("Sex:N", legend=None),
                tooltip=["Sex", alt.Tooltip("Survived:Q", format=".1%")],
            )
            .properties(height=330)
        )
        st.altair_chart(sex_chart, use_container_width=True)

    with col2:
        age_chart = (
            alt.Chart(df.dropna(subset=["Age"]))
            .mark_bar(opacity=0.65)
            .encode(
                x=alt.X("Age:Q", bin=alt.Bin(maxbins=20), title="Age"),
                y=alt.Y("count():Q", title="Passengers"),
                color=alt.Color("Survived:N", title="Survived"),
            )
            .properties(height=330)
        )
        st.altair_chart(age_chart, use_container_width=True)

    st.markdown("#### Segment summary")
    segment = (
        df.groupby(["Pclass", "Sex"], as_index=False)
        .agg(Passengers=("PassengerId", "count"), Survivors=("Survived", "sum"),)
    )
    segment["Survival rate"] = segment["Survivors"] / segment["Passengers"]
    st.dataframe(
        segment,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Survival rate": st.column_config.ProgressColumn(format="%.1%"),
        },
    )

elif page == "Model Performance":
    st.subheader("Model Performance")

    display_results = model_results.copy()
    display_results[["CV ROC AUC", "CV Accuracy", "CV Average Precision"]] *= 100
    display_results[["Holdout ROC AUC", "Holdout Accuracy", "Holdout Brier"]] *= 100

    for column in display_results.columns:
        if column != "Model":
            display_results[column] = display_results[column].round(2)

    st.dataframe(
        display_results,
        use_container_width=True,
        hide_index=True,
        column_config={
            "CV ROC AUC": st.column_config.ProgressColumn(format="%.2f%%", min_value=0, max_value=100),
            "Holdout ROC AUC": st.column_config.NumberColumn(format="%.2f%%"),
            "Holdout Accuracy": st.column_config.NumberColumn(format="%.2f%%"),
        },
    )

    st.markdown("#### 5-fold cross-validation ROC AUC")
    chart = (
        alt.Chart(model_results)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("CV ROC AUC:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1]), title="ROC AUC"),
            y=alt.Y("Model:N", sort="-x", title=None),
            color=alt.Color("Model:N", legend=None),
            tooltip=["Model", alt.Tooltip("CV ROC AUC:Q", format=".1%")],
        )
        .properties(height=330)
    )
    st.altair_chart(chart, use_container_width=True)

    st.markdown("#### Holdout confusion matrix")
    confusion = pd.DataFrame(
        [[100, 10], [22, 47]],
        index=["Actual did not survive", "Actual survived"],
        columns=["Predicted did not survive", "Predicted survived"],
    )
    st.dataframe(confusion, use_container_width=True)

else:
    st.subheader("Data Quality")

    col1, col2, col3 = st.columns(3)
    col1.metric("Rows", f"{len(df):,}")
    col2.metric("Columns", len(df.columns))
    col3.metric("Duplicate rows", int(df.duplicated().sum()))

    missing = (
        df.isna().sum()
        .rename("Missing count")
        .loc[lambda values: values > 0]
        .rename_axis("Column")
        .reset_index()
    )
    missing["Missing %"] = missing["Missing count"] / len(df)

    st.markdown("#### Missing values")
    missing_chart = (
        alt.Chart(missing)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Missing %:Q", axis=alt.Axis(format="%")),
            y=alt.Y("Column:N", sort="-x"),
            tooltip=["Column", "Missing count", alt.Tooltip("Missing %:Q", format=".1%")],
        )
        .properties(height=260)
    )
    st.altair_chart(missing_chart, use_container_width=True)

    st.markdown("#### Cleaning rules")
    rules = pd.DataFrame(
        [
            ("Cabin", "687", "77.1%", "Excluded; too sparse"),
            ("Age", "177", "19.9%", "Median imputation with missing indicator"),
            ("Embarked", "2", "0.2%", "Most-frequent imputation"),
        ],
        columns=["Column", "Missing", "Missing %", "Rule applied"],
    )
    st.dataframe(rules, use_container_width=True, hide_index=True)
