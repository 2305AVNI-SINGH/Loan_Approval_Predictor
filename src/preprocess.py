"""Data loading, cleaning, feature engineering and model-pipeline helpers
for the Loan Approval Predictor.

Written for the "Loan Prediction Problem" dataset (Loan_ID, Gender, Married, ...,
Loan_Status = Y/N). It also works with the similar Kaggle dataset that uses
loan_status = Approved/Rejected, because column names and values are normalised in clean().
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "Loan_Status"                     # created by clean(): "Approved" or "Rejected"
TARGET_CANDIDATES = ["Loan_Status", "loan_status"]
ID_CANDIDATES = ["Loan_ID", "loan_id"]
APPROVED_VALUES = {"y", "yes", "approved", "1", "true"}

# Personal characteristics. They are compared in an experiment, because a fair
# lending model should not depend on them.
DEMOGRAPHIC_CANDIDATES = ["Gender", "Married", "Dependents", "no_of_dependents"]
# The strongest single clue in each dataset (credit history / credit score)
KEY_FEATURE_CANDIDATES = ["Credit_History", "cibil_score"]

ENGINEERED = ["TotalIncome", "LoanToIncome", "EMI"]


def load_data(path):
    """Read the loan CSV file."""
    return pd.read_csv(path)


def clean(df):
    """Clean the raw data.

    - Strip spaces from column names and text values.
    - Drop the ID column (it carries no information).
    - Turn the target into "Approved" / "Rejected" in a column called Loan_Status.
    - Turn Dependents ("0", "1", "2", "3+") into a number.
    Missing values are NOT filled here. They are filled inside the model pipeline,
    so the test data never influences the fill values.
    """
    df = df.copy()
    df.columns = df.columns.str.strip()
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].str.strip()

    target = next(c for c in TARGET_CANDIDATES if c in df.columns)
    approved = df[target].astype(str).str.lower().isin(APPROVED_VALUES)
    df = df.drop(columns=target)
    df[TARGET] = np.where(approved, "Approved", "Rejected")

    df = df.drop(columns=[c for c in ID_CANDIDATES if c in df.columns])

    if "Dependents" in df.columns:
        df["Dependents"] = pd.to_numeric(
            df["Dependents"].astype(str).str.replace("+", "", regex=False), errors="coerce")
    return df


def add_features(df):
    """Add combined features (only when the needed columns exist).

    - TotalIncome  = applicant income + co-applicant income
    - LoanToIncome = loan amount relative to total income
    - EMI          = loan amount divided by the loan term (repayment per month)
    """
    df = df.copy()
    if {"ApplicantIncome", "CoapplicantIncome"} <= set(df.columns):
        df["TotalIncome"] = df["ApplicantIncome"] + df["CoapplicantIncome"]
        if "LoanAmount" in df.columns:
            df["LoanToIncome"] = df["LoanAmount"] / df["TotalIncome"].replace(0, np.nan)
            if "Loan_Amount_Term" in df.columns:
                df["EMI"] = df["LoanAmount"] / df["Loan_Amount_Term"].replace(0, np.nan)
    return df


def split_xy(df):
    """Return the features X and the target y (1 = approved, 0 = rejected)."""
    y = (df[TARGET] == "Approved").astype(int)
    X = df.drop(columns=TARGET)
    return X, y


def make_preprocessor():
    """Fill missing values, scale numbers and one-hot encode text columns.

    Numeric columns: median fill + standard scaling.
    Text columns: most-frequent fill + one-hot encoding.
    """
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([
        ("num", numeric, make_column_selector(dtype_include="number")),
        ("cat", categorical, make_column_selector(dtype_exclude="number")),
    ])


def make_pipeline(classifier):
    """Preprocessing + classifier as one object (prevents data leakage)."""
    return Pipeline([("prep", make_preprocessor()), ("model", classifier)])


def feature_importance_by_column(pipeline):
    """Importance of each original column (one-hot columns are summed back together).

    Works for tree models (feature_importances_) and Logistic Regression (|coefficients|).
    The values are scaled to add up to 1.
    """
    prep, model = pipeline.steps[0][1], pipeline.steps[-1][1]
    names = prep.get_feature_names_out()           # e.g. "num__LoanAmount", "cat__Property_Area_Urban"
    values = model.feature_importances_ if hasattr(model, "feature_importances_") else np.abs(model.coef_[0])
    columns = list(pipeline.feature_names_in_)

    def original_column(name):
        name = name.split("__", 1)[1]
        matches = [c for c in columns if name == c or name.startswith(c + "_")]
        return max(matches, key=len)               # longest match handles names like Loan_Amount_Term

    series = pd.Series(values, index=[original_column(n) for n in names]).groupby(level=0).sum()
    return (series / series.sum()).sort_values(ascending=False)


   
