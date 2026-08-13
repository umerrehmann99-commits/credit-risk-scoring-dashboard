
import html
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from textwrap import dedent

# ---------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------

st.set_page_config(
    
    page_title="Credit Risk Scorer",
    page_icon="📊",
    layout="wide"
)
st.markdown("""
<style>

/* MAIN APP */
.stApp {
    background:
        radial-gradient(circle at 10% 0%, rgba(59,130,246,0.15), transparent 32%),
        radial-gradient(circle at 90% 10%, rgba(168,85,247,0.13), transparent 30%),
        #0b1020;
    color: #f8fafc;
}

.block-container {
    max-width: 1280px;
    padding-top: 2.5rem;
    padding-bottom: 4rem;
}

/* HEADINGS */
h1 {
    font-size: 3rem !important;
    font-weight: 800 !important;
    letter-spacing: -1.5px;

    background: linear-gradient(
        90deg,
        #ffffff 0%,
        #93c5fd 45%,
        #c4b5fd 100%
    );

    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

h2, h3 {
    color: #f8fafc !important;
    font-weight: 700 !important;
}

/* INPUT LABELS */
label {
    color: #dbeafe !important;
    font-weight: 600 !important;
}

/* INPUTS */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div {
    background: rgba(30, 41, 59, 0.90) !important;
    border: 1px solid rgba(148, 163, 184, 0.22) !important;
    border-radius: 12px !important;
    min-height: 48px;
}

div[data-baseweb="select"] > div:hover,
div[data-baseweb="input"] > div:hover {
    border-color: #60a5fa !important;
}

/* BUTTON */
.stButton > button {
    width: 100%;
    border: none !important;
    border-radius: 12px !important;
    padding: 0.9rem 1.4rem !important;

    background: linear-gradient(
        90deg,
        #2563eb 0%,
        #7c3aed 100%
    ) !important;

    color: white !important;
    font-size: 1rem !important;
    font-weight: 700 !important;

    box-shadow: 0 10px 30px rgba(37,99,235,0.25);
    transition: all 0.2s ease;
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 14px 34px rgba(124,58,237,0.35);
}

/* METRIC CARDS */
div[data-testid="stMetric"] {
    background: linear-gradient(
        145deg,
        rgba(30,41,59,0.96),
        rgba(15,23,42,0.96)
    );

    border: 1px solid rgba(148,163,184,0.16);
    border-radius: 16px;
    padding: 22px 24px;
    box-shadow: 0 12px 35px rgba(0,0,0,0.22);
}

div[data-testid="stMetricLabel"] {
    color: #94a3b8 !important;
}

div[data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-weight: 800 !important;
}

/* ALERTS */
div[data-testid="stAlert"] {
    border-radius: 14px !important;
}

hr {
    border-color: rgba(148,163,184,0.15) !important;
}

[data-testid="stCaptionContainer"] {
    color: #94a3b8 !important;
}

/* HIDE DEFAULT STREAMLIT UI */
#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)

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

st.markdown(
    """
    <div style="padding: 10px 0 14px 0;">
        <div style="
            display:inline-block;
            padding:6px 12px;
            border-radius:999px;
            background:rgba(59,130,246,0.12);
            border:1px solid rgba(96,165,250,0.25);
            color:#93c5fd;
            font-size:12px;
            font-weight:700;
            letter-spacing:0.7px;
        ">
            MACHINE LEARNING · CREDIT ANALYTICS
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

st.title("Credit Risk Intelligence")

st.caption(
    "Probability-based borrower risk assessment with "
    "explainable Logistic Regression."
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

    # -----------------------------------------------------
    # BUILD APPLICANT DATA
    # -----------------------------------------------------

    applicant = pd.DataFrame(
        [{
            col: inputs[col]
            for col in feature_columns
        }]
    )

    processed = preprocessor.transform(applicant)

    # -----------------------------------------------------
    # PREDICTION
    # -----------------------------------------------------

    bad_index = np.where(
        model.classes_ == 0
    )[0][0]

    bad_probability = model.predict_proba(
        processed
    )[0, bad_index]

    risk_score = round(
        850 - (bad_probability * 550)
    )

    risk_percent = bad_probability * 100


    # -----------------------------------------------------
    # CATEGORY + COLORS
    # -----------------------------------------------------

    if bad_probability < 0.25:

        category = "LOW RISK"
        category_color = "#22c55e"
        category_soft = "rgba(34, 197, 94, 0.12)"
        category_border = "rgba(34, 197, 94, 0.35)"

    elif bad_probability < 0.50:

        category = "MEDIUM RISK"
        category_color = "#f59e0b"
        category_soft = "rgba(245, 158, 11, 0.12)"
        category_border = "rgba(245, 158, 11, 0.35)"

    else:

        category = "HIGH RISK"
        category_color = "#ef4444"
        category_soft = "rgba(239, 68, 68, 0.12)"
        category_border = "rgba(239, 68, 68, 0.35)"


    decision = (
        "REVIEW REQUIRED"
        if bad_probability >= threshold
        else "LOW-RISK PASS"
    )

    decision_color = (
        "#22c55e"
        if decision == "LOW-RISK PASS"
        else category_color
    )


    # -----------------------------------------------------
    # RESULT
    # -----------------------------------------------------

    st.divider()
    st.subheader("Applicant Risk Profile")

    st.markdown(
        f"""
        <div style="
            display:grid;
            grid-template-columns:repeat(3, 1fr);
            gap:18px;
            margin:18px 0 26px 0;
        ">

            <div style="
                background:linear-gradient(
                    145deg,
                    rgba(30,41,59,0.96),
                    rgba(15,23,42,0.96)
                );
                border:1px solid rgba(59,130,246,0.35);
                border-top:3px solid #3b82f6;
                border-radius:18px;
                padding:24px;
            ">
                <div style="
                    color:#93c5fd;
                    font-size:12px;
                    font-weight:700;
                    letter-spacing:0.6px;
                ">
                    BAD CREDIT PROBABILITY
                </div>

                <div style="
                    color:white;
                    font-size:38px;
                    font-weight:800;
                    margin-top:8px;
                ">
                    {bad_probability:.1%}
                </div>
            </div>


            <div style="
                background:linear-gradient(
                    145deg,
                    rgba(30,41,59,0.96),
                    rgba(15,23,42,0.96)
                );
                border:1px solid rgba(139,92,246,0.35);
                border-top:3px solid #8b5cf6;
                border-radius:18px;
                padding:24px;
            ">
                <div style="
                    color:#c4b5fd;
                    font-size:12px;
                    font-weight:700;
                    letter-spacing:0.6px;
                ">
                    MODEL RISK SCORE
                </div>

                <div style="
                    color:white;
                    font-size:38px;
                    font-weight:800;
                    margin-top:8px;
                ">
                    {risk_score}
                </div>

                <div style="
                    color:#64748b;
                    font-size:11px;
                    margin-top:3px;
                ">
                    Custom 300–850 scale
                </div>
            </div>


            <div style="
                background:{category_soft};
                border:1px solid {category_border};
                border-top:3px solid {category_color};
                border-radius:18px;
                padding:24px;
            ">
                <div style="
                    color:#94a3b8;
                    font-size:12px;
                    font-weight:700;
                    letter-spacing:0.6px;
                ">
                    RISK CATEGORY
                </div>

                <div style="
                    display:flex;
                    align-items:center;
                    gap:12px;
                    margin-top:12px;
                ">

                    <div style="
                        width:17px;
                        height:17px;
                        border-radius:50%;
                        background:{category_color};
                        box-shadow:0 0 18px {category_color};
                    ">
                    </div>

                    <div style="
                        color:{category_color};
                        font-size:28px;
                        font-weight:800;
                    ">
                        {category}
                    </div>

                </div>
            </div>

        </div>


        <div style="
            background:rgba(15,23,42,0.70);
            border:1px solid rgba(148,163,184,0.15);
            border-radius:18px;
            padding:22px 24px;
            margin-bottom:18px;
        ">

            <div style="
                display:flex;
                justify-content:space-between;
                margin-bottom:14px;
            ">

                <span style="
                    color:#94a3b8;
                    font-size:12px;
                    font-weight:700;
                    letter-spacing:0.6px;
                ">
                    RISK GAUGE
                </span>

                <span style="
                    color:{category_color};
                    font-weight:800;
                ">
                    {risk_percent:.1f}%
                </span>

            </div>


            <div style="
                position:relative;
                height:12px;
                border-radius:999px;
                background:linear-gradient(
                    90deg,
                    #22c55e 0%,
                    #22c55e 25%,
                    #f59e0b 25%,
                    #f59e0b 50%,
                    #ef4444 50%,
                    #ef4444 100%
                );
            ">

                <div style="
                    position:absolute;
                    left:calc({risk_percent:.1f}% - 10px);
                    top:-5px;
                    width:22px;
                    height:22px;
                    background:white;
                    border:4px solid {category_color};
                    border-radius:50%;
                    box-shadow:0 0 14px {category_color};
                ">
                </div>

            </div>


            <div style="
                display:flex;
                justify-content:space-between;
                margin-top:10px;
                color:#64748b;
                font-size:11px;
            ">
                <span>LOW &lt; 25%</span>
                <span>MEDIUM 25–50%</span>
                <span>HIGH ≥ 50%</span>
            </div>

        </div>


        <div style="
            padding:18px 20px;
            border-radius:14px;
            background:{category_soft};
            border:1px solid {category_border};
            margin-bottom:28px;
        ">

            <span style="
                color:#94a3b8;
                font-size:13px;
            ">
                DECISION
            </span>

            <span style="
                color:{decision_color};
                font-size:15px;
                font-weight:800;
                margin-left:10px;
            ">
                {decision}
            </span>

        </div>
        """,
        unsafe_allow_html=True
    )


    # -----------------------------------------------------
    # INDIVIDUAL EXPLANATION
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
            "categorical__",
            "",
            regex=False
        )
        .str.replace(
            "numeric__",
            "",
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


    # -----------------------------------------------------
    # EXPLANATION UI
    # -----------------------------------------------------

    st.subheader(
        "Why did the model give this result?"
    )

    risk_col, protective_col = st.columns(2)

    with risk_col:

        st.markdown("### 🔴 Top Risk Factors")

        for _, row in risk_factors.iterrows():

            st.write(
                f"• {row['Feature']} "
                f"({row['Contribution']:.3f})"
            )


    with protective_col:

        st.markdown("### 🟢 Protective Factors")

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
