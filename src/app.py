"""Streamlit dashboard for the Loan Approval Predictor.

Run `python src/train.py --data_path data/loan_data.csv` first (creates outputs/model.pkl),
then start the dashboard with:
    streamlit run app.py
"""

import os
import sys

import joblib
import pandas as pd
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from preprocess import ENGINEERED, TARGET, add_features, clean, load_data, split_xy  # noqa: E402

DATA_PATH = "data/loan_data.csv"
MODEL_PATH = "outputs/model.pkl"
RESULTS_PATH = "outputs/results.csv"
EXTRA_PATH = "outputs/results_extra.csv"

st.set_page_config(page_title="Loan Approval Predictor", layout="wide")
st.title("Loan Approval Predictor")
st.caption("Predict whether a loan application would be approved, based on past decisions in the dataset.")
st.warning("Educational project only. The model imitates past approval decisions in one small dataset. "
           "It does not measure whether a person can repay a loan and must not be used for real lending decisions.")

try:
    raw = clean(load_data(DATA_PATH))
    model = joblib.load(MODEL_PATH)
except FileNotFoundError:
    st.error("Data or model not found. Run `python src/train.py --data_path data/loan_data.csv` first.")
    st.stop()

X, y = split_xy(raw)
# Inputs are the original columns. Combined features (TotalIncome, ...) are computed automatically.
input_columns = [c for c in model.feature_names_in_ if c not in ENGINEERED]

tab_predict, tab_data, tab_results = st.tabs(["Predict", "Data insights", "Model results"])

# ---- Tab 1: prediction ----
with tab_predict:
    st.subheader("Enter the applicant details")
    st.write("Defaults are the typical (median or most common) values in the dataset.")
    cols = st.columns(3)
    chosen = {}
    for i, feature in enumerate(input_columns):
        box = cols[i % 3]
        series = X[feature]
        if pd.api.types.is_numeric_dtype(series):
            chosen[feature] = box.number_input(
                feature, min_value=float(series.min()), max_value=float(series.max()),
                value=float(series.median()))
        else:
            options = sorted(series.dropna().unique())
            chosen[feature] = box.selectbox(feature, options, index=options.index(series.mode()[0]))

    if st.button("Predict", type="primary"):
        row = add_features(pd.DataFrame([chosen]))[list(model.feature_names_in_)]
        p_approved = float(model.predict_proba(row)[0, 1])
        if p_approved >= 0.5:
            st.success(f"Predicted: APPROVED (probability {p_approved:.1%})")
        else:
            st.error(f"Predicted: REJECTED (probability of approval {p_approved:.1%})")
        st.progress(p_approved, text="Probability of approval")

# ---- Tab 2: data insights ----
with tab_data:
    st.subheader("Class balance")
    st.bar_chart(raw[TARGET].value_counts())

    st.subheader("Approval rate by feature value")
    categorical = [c for c in input_columns if not pd.api.types.is_numeric_dtype(X[c])]
    low_cardinality = [c for c in input_columns if pd.api.types.is_numeric_dtype(X[c]) and X[c].nunique() <= 5]
    choices = categorical + low_cardinality
    default = choices.index("Credit_History") if "Credit_History" in choices else 0
    feature = st.selectbox("Feature", choices, index=default, key="insight_feature")
    rate = raw.groupby(feature)[TARGET].apply(lambda s: (s == "Approved").mean() * 100)
    st.bar_chart(rate)
    st.caption("Percentage of applications with this value that were approved.")

# ---- Tab 3: model results ----
with tab_results:
    if os.path.exists(RESULTS_PATH):
        st.subheader("Model comparison")
        st.dataframe(pd.read_csv(RESULTS_PATH, index_col=0))
    if os.path.exists(EXTRA_PATH):
        st.subheader("What does the model rely on?")
        st.dataframe(pd.read_csv(EXTRA_PATH, index_col=0))
    st.caption("Wrongly Approved: rejected applicants predicted as approved. "
               "Wrongly Rejected: approved applicants predicted as rejected.")
