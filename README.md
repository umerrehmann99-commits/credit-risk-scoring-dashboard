# Credit Risk Scoring Dashboard

An end-to-end machine learning project for estimating borrower credit risk using the **German Credit dataset**.

The project goes beyond a simple Good/Bad prediction by providing:

* Probability of bad credit
* Custom 300–850 model risk score
* Low / Medium / High risk categories
* Applicant-level explanations
* Threshold-based review decisions
* Protected-feature exclusion
* Interactive Streamlit dashboard

## Live Demo

**[Open the Credit Risk Scoring Dashboard](https://credit-risk-scoring-dashboard.streamlit.app/)**

---

## Dashboard Preview

> Add your final dashboard screenshot to an `assets` folder as `dashboard.png`.

![Credit Risk Scoring Dashboard](assets/dashboard.png)

---

## Project Overview

Traditional classification accuracy alone is not enough for a credit-risk problem.

A particularly important question is:

> **How many genuinely high-risk borrowers does the model correctly identify?**

For this reason, this project focuses heavily on:

* Bad-credit recall
* Precision
* F1-score
* ROC-AUC
* Probability estimates
* Decision-threshold optimization

The final application converts the model output into an easy-to-understand borrower risk profile.

---

## Dataset

The project uses the **German Credit dataset**, containing:

* **1,000 applicants**
* **20 original predictor variables**
* Binary target:

  * `0` = Bad Credit
  * `1` = Good Credit

The data contains a combination of numerical and categorical variables including:

* Credit history
* Loan amount
* Loan duration
* Savings
* Employment duration
* Housing
* Property
* Existing credits
* Installment information
* Loan purpose

---

## Machine Learning Workflow

The project was developed through the following workflow:

1. Data inspection and cleaning
2. Target identification
3. Stratified train/test splitting
4. Dedicated validation split
5. Categorical feature encoding
6. Numerical feature scaling
7. Logistic Regression baseline
8. Decision Tree comparison
9. Random Forest comparison
10. ROC-AUC evaluation
11. Probability-of-default estimation
12. Decision-threshold optimization
13. Protected-feature exclusion
14. Final model retraining
15. Applicant-level explainability
16. Custom model risk scoring
17. Interactive Streamlit deployment

---

## Data Splitting Strategy

The 1,000 observations were initially divided into:

* **800 training observations**
* **200 test observations**

The training portion was further divided into:

* **640 model-training observations**
* **160 validation observations**

The validation set was used for model and threshold selection.

The model was subsequently retrained using the complete 800-row training portion.

---

## Preprocessing

Categorical variables are transformed using:

```python
OneHotEncoder(handle_unknown="ignore")
```

Numerical variables are standardized using:

```python
StandardScaler()
```

Both operations are handled through a Scikit-learn `ColumnTransformer`.

The preprocessing pipeline is fitted only on training data and reused for new applicants.

---

## Models Evaluated

Three classification models were compared:

| Model               | Accuracy | Bad Recall | Bad F1 |    ROC-AUC |
| ------------------- | -------: | ---------: | -----: | ---------: |
| Logistic Regression |   77.5%* |     43.8%* | 53.8%* |     0.789* |
| Decision Tree       |   70.0%* |     20.8%* | 29.4%* |     0.718* |
| Random Forest       |   76.9%* |     45.8%* | 54.3%* | **0.805*** |

*Validation-set performance at the models' default classification thresholds.

Random Forest achieved the strongest default validation ROC-AUC, while Logistic Regression remained highly competitive and offered substantially easier interpretation.

---

## Why Logistic Regression?

The final project uses Logistic Regression because it provides a useful combination of:

* Competitive predictive performance
* Probability estimates
* Transparent coefficients
* Easier applicant-level explanations
* Easier interpretation than tree ensembles
* Better suitability for an explainable portfolio credit-risk project

The final model is therefore designed around both **prediction and interpretability**.

---

## Decision Threshold Optimization

The normal binary-classification threshold is:

```text
0.50
```

However, using 0.50 resulted in too many bad-credit borrowers being missed.

Thresholds were evaluated on the validation data.

For the protected-feature-excluded Logistic Regression model:

| Threshold |  Accuracy | Bad Precision | Bad Recall |    Bad F1 |
| --------- | --------: | ------------: | ---------: | --------: |
| 0.20      |     68.1% |         48.1% |  **77.1%** |     59.2% |
| **0.25**  | **71.2%** |     **51.5%** |  **72.9%** | **60.3%** |
| 0.30      |     73.8% |         55.0% |      68.8% |     61.1% |
| 0.40      |     76.9% |         61.7% |      60.4% |     61.1% |
| 0.50      |     77.5% |         68.8% |      45.8% |     55.0% |

A threshold of **0.25** was selected to prioritize detection of risky borrowers while maintaining a reasonable precision/accuracy trade-off.

---

## Final Model Performance

The final protected-feature-excluded Logistic Regression model achieved:

| Metric               |    Result |
| -------------------- | --------: |
| Accuracy             | **66.0%** |
| Bad Credit Precision | **46.0%** |
| Bad Credit Recall    | **76.7%** |
| Bad Credit F1-score  | **57.5%** |
| ROC-AUC              | **0.747** |

The model correctly identified:

* **46 of 60** bad-credit borrowers
* Only **14 of 60** bad-credit borrowers were missed

High recall was intentionally prioritized because failing to detect a genuinely risky borrower can be particularly costly in a credit-risk setting.

---

## Probability-Based Risk Scoring

Instead of returning only:

```text
Good Credit
```

or:

```text
Bad Credit
```

the model generates a probability of bad credit.

Example:

```text
Bad Credit Probability: 12.0%
```

This probability drives the rest of the risk-assessment system.

---

## Model Risk Score

Bad-credit probability is converted into a custom score between:

```text
300 – 850
```

Higher score indicates lower predicted risk.

Conceptually:

```text
Lower probability of bad credit
        ↓
Higher model risk score
        ↓
Lower estimated borrower risk
```

Example:

```text
Bad Credit Probability: 12.0%
Model Risk Score:       784
Risk Category:          LOW RISK
```

> This is a custom portfolio risk score and is **not a FICO score**.

---

## Risk Categories

Applicants are grouped into three model-defined categories:

| Bad Credit Probability | Category       |
| ---------------------- | -------------- |
| `< 25%`                | 🟢 Low Risk    |
| `25% – < 50%`          | 🟡 Medium Risk |
| `≥ 50%`                | 🔴 High Risk   |

A separate operational decision is generated using the selected 25% threshold:

```text
LOW-RISK PASS
```

or:

```text
REVIEW REQUIRED
```

---

## Explainability

The application provides both:

### Global Model Explainability

Logistic Regression coefficients show which encoded features have the strongest relationship with Good or Bad Credit predictions.

### Applicant-Level Explainability

For every scored applicant, the application calculates individual feature contributions.

The dashboard then displays:

```text
Top Risk Factors
```

and:

```text
Protective Factors
```

This allows a user to understand not only **what** the model predicted, but also **why** the applicant received that result.

---

## Protected-Feature Exclusion

Two variables were excluded from the final decision model:

```text
personal_status_sex
foreign_worker
```

The objective was to reduce direct reliance on demographic/protected information.

Interestingly, after exclusion, validation ROC-AUC remained competitive.

### Important Fairness Note

Removing protected attributes does **not guarantee fairness**.

Other variables may act as proxies for protected characteristics, so a production credit-risk model would require deeper fairness testing and regulatory review.

For this reason, the project describes the final model as:

> **Protected-feature-excluded**

rather than claiming that it is completely bias-free or fairness-safe.

---

## Streamlit Dashboard

The deployed application includes:

* Two-column applicant input form
* Probability-based credit-risk prediction
* Custom model risk score
* Dynamic risk category
* Colored risk gauge
* Threshold-based review decision
* Top applicant risk factors
* Protective factors
* Responsive browser-based interface

The interface is designed as a portfolio demonstration of how a machine-learning model can be converted into an understandable decision-support application.

---

## Tech Stack

* **Python**
* **Pandas**
* **NumPy**
* **Scikit-learn**
* **Joblib**
* **Streamlit**
* **GitHub**
* **Streamlit Community Cloud**

---

## Repository Structure

```text
credit-risk-scoring-dashboard/
│
├── app.py
├── credit_risk_model.joblib
├── requirements.txt
├── README.md
│
├── assets/
│   └── dashboard.png
│
└── credit_risk_model.ipynb
```

The notebook file can be added after cleaning the development notebook.

---

## Running the Project Locally

Clone the repository:

```bash
git clone https://github.com/umerrehmann99-commits/credit-risk-scoring-dashboard.git
```

Enter the project directory:

```bash
cd credit-risk-scoring-dashboard
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

Then open the local Streamlit URL shown in the terminal.

---

## Model Persistence

The final deployment bundle is stored as:

```text
credit_risk_model.joblib
```

It contains:

* Trained Logistic Regression model
* Fitted preprocessing pipeline
* Decision threshold
* Feature configuration
* Protected-feature list
* Input metadata

The deployment environment is version-pinned through `requirements.txt` to maintain compatibility with the serialized Scikit-learn model.

---

## Limitations

This project has several important limitations:

* The German Credit dataset contains only 1,000 observations.
* The dataset is relatively old and may not represent modern borrowers.
* Predictive performance is suitable for demonstration, not real lending deployment.
* The custom 300–850 score is not an industry-standard credit score.
* Removing protected features does not eliminate all possible bias.
* Logistic Regression assumes relationships that may be too simple for some real-world credit behavior.
* More robust model validation would be required before real financial use.
* Regulatory, legal and human-review requirements are outside the scope of this portfolio project.

---

## Future Improvements

Possible future extensions include:

* Cross-validation
* Hyperparameter optimization
* Probability calibration
* SHAP explanations
* Fairness metrics
* Proxy-feature analysis
* Calibration curves
* Cost-sensitive learning
* More advanced gradient-boosting models
* Larger and more recent datasets
* Model monitoring
* Drift detection
* Authentication and persistent scoring history

---

## Disclaimer

This application was created for **educational and portfolio demonstration purposes**.

It should **not** be used to make real lending, credit approval, financial eligibility or other high-impact decisions.

---

## Author

Built as an end-to-end machine learning portfolio project demonstrating:

**Data preprocessing → model evaluation → threshold optimization → responsible feature selection → explainability → deployment.**
