
import html
import joblib
import numpy as np
import pandas as pd
import streamlit as st


# ---------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------

st.set_page_config(
    page_title="Credit Risk Scorer",
    page_icon="📊",
    layout="wide"
)


# ---------------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------------

bundle = joblib.load("credit_risk_model.joblib")

model = bundle["model"]
preprocessor = bundle["preprocessor"]
threshold = bundle["threshold"]
feature_columns = bundle["feature_columns"]
field_config = bundle["field_config"]


FRIENDLY_LABELS = {
    "status": "Checking Account Status",
    "duration": "Loan Duration (Months)",
    "credit_history": "Credit History",
    "purpose": "Loan Purpose",
    "amount": "Loan Amount",
    "savings": "Savings",
    "employment_duration": "Employment Duration",
    "installment_rate": "Installment Rate",
    "other_debtors": "Other Debtors / Guarantor",
    "present_residence": "Years at Current Residence",
    "property": "Property",
    "age": "Age",
    "other_installment_plans": "Other Installment Plans",
    "housing": "Housing",
    "number_credits": "Existing Credits",
    "job": "Employment Type",
    "people_liable": "Dependents",
    "telephone": "Registered Telephone"
}


# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------

st.title("Credit Risk Scoring Dashboard")

st.caption(
    "Protected-feature-excluded Logistic Regression model · "
    "Probability-based risk assessment"
)


# ---------------------------------------------------------
# INPUT FORM
# ---------------------------------------------------------

st.subheader("Applicant Information")

inputs = {}

col_left, col_right = st.columns(2)

for i, feature in enumerate(feature_columns):

    config = field_config[feature]

    label = FRIENDLY_LABELS.get(
        feature,
        feature.replace("_", " ").title()
    )

    container = col_left if i % 2 == 0 else col_right

    with container:

        if config["type"] == "categorical":

            default_index = config["options"].index(
                config["default"]
            )

            inputs[feature] = st.selectbox(
                label,
                options=config["options"],
                index=default_index,
                key=feature
            )

        else:

            if config["integer"]:

                inputs[feature] = st.number_input(
                    label,
                    min_value=int(config["min"]),
                    max_value=int(config["max"]),
                    value=int(config["default"]),
                    step=1,
                    key=feature
                )

            else:

                inputs[feature] = st.number_input(
                    label,
                    min_value=float(config["min"]),
                    max_value=float(config["max"]),
                    value=float(config["default"]),
                    key=feature
                )


# ---------------------------------------------------------
# CALCULATE
# ---------------------------------------------------------

if st.button(
    "Calculate Credit Risk",
    type="primary",
    use_container_width=True
):

    applicant = pd.DataFrame(
        [{
            col: inputs[col]
            for col in feature_columns
        }]
    )

    processed = preprocessor.transform(applicant)

    bad_index = np.where(
        model.classes_ == 0
    )[0][0]

    bad_probability = model.predict_proba(
        processed
    )[0, bad_index]

    risk_score = round(
        850 - bad_probability * 550
    )


    # -----------------------------------------------------
    # CATEGORY
    # -----------------------------------------------------

    if bad_probability < 0.25:
        category = "LOW RISK"
        category_icon = "🟢"

    elif bad_probability < 0.50:
        category = "MEDIUM RISK"
        category_icon = "🟡"

    else:
        category = "HIGH RISK"
        category_icon = "🔴"


    decision = (
        "REVIEW REQUIRED"
        if bad_probability >= threshold
        else "LOW-RISK PASS"
    )


    # -----------------------------------------------------
    # MAIN METRICS
    # -----------------------------------------------------

    st.divider()

    st.subheader("Applicant Risk Profile")

    m1, m2, m3 = st.columns(3)

    m1.metric(
        "Bad Credit Probability",
        f"{bad_probability:.1%}"
    )

    m2.metric(
        "Model Risk Score",
        f"{risk_score}"
    )

    m3.metric(
        "Risk Category",
        f"{category_icon} {category}"
    )

    st.progress(
        min(float(bad_probability), 1.0)
    )

    if decision == "REVIEW REQUIRED":
        st.warning(
            f"Decision: {decision} — "
            f"review threshold is {threshold:.0%}."
        )

    else:
        st.success(
            f"Decision: {decision}"
        )


    # -----------------------------------------------------
    # EXPLANATION
    # -----------------------------------------------------

    if hasattr(processed, "toarray"):
        values = processed.toarray().ravel()

    else:
        values = np.asarray(processed).ravel()


    feature_names = (
        preprocessor.get_feature_names_out()
    )

    coefficients = model.coef_[0]

    contributions = values * coefficients


    explanation = pd.DataFrame({
        "Feature": feature_names,
        "Contribution": contributions
    })


    explanation = explanation[
        explanation["Contribution"].abs() > 1e-10
    ].copy()


    explanation["Feature"] = (
        explanation["Feature"]
        .str.replace(
            "categorical__", "",
            regex=False
        )
        .str.replace(
            "numeric__", "",
            regex=False
        )
        .str.replace(
            "_",
            " ",
            regex=False
        )
    )


    risk_factors = (
        explanation
        .sort_values("Contribution")
        .head(3)
    )


    protective_factors = (
        explanation
        .sort_values(
            "Contribution",
            ascending=False
        )
        .head(3)
    )


    st.subheader("Why did the model give this result?")

    r1, r2 = st.columns(2)


    with r1:

        st.markdown("#### 🔴 Top Risk Factors")

        for _, row in risk_factors.iterrows():

            st.write(
                f"• {row['Feature']} "
                f"({row['Contribution']:.3f})"
            )


    with r2:

        st.markdown("#### 🟢 Protective Factors")

        for _, row in protective_factors.iterrows():

            st.write(
                f"• {row['Feature']} "
                f"(+{row['Contribution']:.3f})"
            )


    # -----------------------------------------------------
    # DISCLAIMER
    # -----------------------------------------------------

    st.info(
        "Protected decision features "
        "`personal_status_sex` and `foreign_worker` "
        "are excluded. This project is for educational "
        "and portfolio demonstration purposes and is not "
        "an actual lending decision system."
    )
