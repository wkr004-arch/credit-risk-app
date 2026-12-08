from pathlib import Path
import pickle

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Consumer Credit Risk | William Robinson and Adam Hanselman")
st.title("Consumer Credit Risk | William Robinson and Adam Hanselman")
st.caption("Authors: William Robinson and Adam Hanselman")
st.caption("ANOP 330 class demo. Use example applicant information.")

model_path = Path(__file__).with_name("model.pkl")
if not model_path.is_file():
    st.error("Add model.pkl to the same GitHub folder as app.py.")
    st.stop()

with model_path.open("rb") as model_file:
    package = pickle.load(model_file)

ranges = package["input_ranges"]
home_options = {
    "RENT": "Rent",
    "MORTGAGE": "Mortgage",
    "OWN": "Own",
    "OTHER": "Other",
}
purpose_options = {
    "debt_consolidation": "Debt consolidation",
    "credit_card": "Credit card",
    "home_improvement": "Home improvement",
    "small_business": "Small business",
    "other": "Other",
}

with st.form("loan_application"):
    values = {}
    for name, label, example, step in [
        ("fico_n", "FICO score", 690.0, 0.5),
        ("revenue", "Annual income ($)", 60000.0, 1000.0),
        ("loan_amnt", "Loan amount ($)", 15000.0, 100.0),
        ("dti_n", "Debt-to-income ratio (%)", 20.0, 0.1),
    ]:
        low, high = map(float, ranges[name])
        values[name] = st.number_input(
            label, min_value=low, max_value=high,
            value=min(max(example, low), high), step=step,
        )
    values["home_ownership_n"] = st.selectbox(
        "Home ownership", list(home_options), format_func=home_options.get
    )
    values["purpose_group"] = st.selectbox(
        "Loan purpose", list(purpose_options), format_func=purpose_options.get
    )
    submitted = st.form_submit_button("Estimate default risk")

if submitted:
    applicant = pd.DataFrame([values])
    applicant["loan_to_income"] = applicant["loan_amnt"] / applicant["revenue"]
    applicant = pd.get_dummies(
        applicant, columns=["home_ownership_n", "purpose_group"], dtype=int
    )
    applicant = applicant.reindex(columns=package["columns"], fill_value=0)

    probability = package["model"].predict_proba(applicant)[0, 1]
    cutoff = package["cutoff"]
    high_risk = bool(probability >= cutoff)
    predicted_class = "Default" if high_risk else "Fully paid"
    recommendation = "Send to credit committee" if high_risk else "Approve"

    st.metric("Estimated probability of default", f"{probability:.1%}")
    st.write(f"Predicted class at the {cutoff:.0%} cutoff: **{predicted_class}**")
    st.write(f"Recommendation: **{recommendation}**")
