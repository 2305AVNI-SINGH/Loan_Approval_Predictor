# Project Documentation: Loan Approval Predictor

**Author:** Avni Singh
**Dataset:** Loan Prediction Problem dataset (Kaggle)
**Task:** Binary classification, loan approved vs rejected

This document explains how the project is organised, how the code works, how to reproduce the results, and the main design decisions. For a short summary and the results, see [README.md](README.md).

> **Disclaimer:** This is an educational project. The model imitates past approval decisions in one small dataset. It does not measure whether a person can repay a loan, and it must not be used for real lending decisions.

---

## Table of contents

1. [Project overview](#1-project-overview)
2. [Repository structure](#2-repository-structure)
3. [Setup and installation](#3-setup-and-installation)
4. [Data description](#4-data-description)
5. [Pipeline overview](#5-pipeline-overview)
6. [Code reference](#6-code-reference)
7. [Modelling and evaluation](#7-modelling-and-evaluation)
8. [Dashboard](#8-dashboard)
9. [Notebook](#9-notebook)
10. [Assumptions and limitations](#10-assumptions-and-limitations)
11. [Troubleshooting](#11-troubleshooting)
12. [Future improvements](#12-future-improvements)
13. [Glossary](#13-glossary)
14. [Source code](#14-source-code)

---

## 1. Project overview

Banks review many loan applications. This project learns from past applications to predict whether a new application would be **approved or rejected**. It covers the full workflow of a small classification project:

- Data loading, inspection and cleaning
- Handling missing values without data leakage
- Exploratory data analysis (EDA) and visualisation
- Feature engineering (total income, loan-to-income ratio, monthly repayment)
- Comparison of four models against a simple baseline using cross-validation
- Experiments that show what the model relies on, including personal characteristics
- An interactive Streamlit dashboard

## 2. Repository structure

```
loan-approval-predictor/
├── README.md              Short overview, results and findings
├── DOCUMENTATION.md       This document
├── app.py                 Streamlit dashboard
├── requirements.txt       Python dependencies
├── .gitignore             Files excluded from Git
├── data/
│   └── loan_data.csv      The dataset
├── notebooks/
│   └── loan_approval_predictor.ipynb   EDA, experiments and plots
├── src/
│   ├── preprocess.py      Cleaning, feature engineering and pipeline helpers
│   └── train.py           Training and evaluation script
└── outputs/               Created by train.py (results, model, plots)
```

| Path | Purpose |
|---|---|
| `src/preprocess.py` | Data preparation code shared by `train.py` and `app.py` |
| `src/train.py` | Trains and compares the models, saves the best one |
| `app.py` | Loads the saved model and serves the dashboard |
| `notebooks/loan_approval_predictor.ipynb` | The full exploratory workflow with plots |
| `outputs/` | Generated files. The model file `*.pkl` is excluded from Git |

## 3. Setup and installation

**Requirements:** Python 3.9 or newer.

1. Get the code:
   ```bash
   git clone <your-repo-url>
   cd loan-approval-predictor
   ```
2. (Optional) create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate        # Windows: venv\Scripts\activate
   ```
3. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Put the dataset in `data/loan_data.csv`. Download the training file of the Loan Prediction Problem dataset from Kaggle and rename it.

**Dependencies:** pandas, numpy, scikit-learn, matplotlib, seaborn, joblib, streamlit.

## 4. Data description

The training file has about 614 rows. Each row is one loan application.

| Column | Type | Description |
|---|---|---|
| `Loan_ID` | text | Application ID. Dropped, it carries no information |
| `Gender` | text | Male or Female |
| `Married` | text | Yes or No |
| `Dependents` | text | 0, 1, 2 or 3+ (converted to a number) |
| `Education` | text | Graduate or Not Graduate |
| `Self_Employed` | text | Yes or No |
| `ApplicantIncome` | number | Applicant's monthly income |
| `CoapplicantIncome` | number | Co-applicant's monthly income (0 if none) |
| `LoanAmount` | number | Loan amount in thousands |
| `Loan_Amount_Term` | number | Loan term in months |
| `Credit_History` | number | 1 if credit guidelines are met, else 0 |
| `Property_Area` | text | Urban, Semiurban or Rural |
| `Loan_Status` | text | **Target.** `Y` = approved, `N` = rejected |

### Data quality notes

- **Missing values:** several columns have missing values (for example `Credit_History`, `Self_Employed`, `LoanAmount`, `Gender` and `Dependents`). The notebook and `train.py` print the exact counts.
- **Class balance:** about 69% of applications were approved, so a model that always says "approved" already scores about 69% accuracy. This is why a majority-class baseline is included.
- **Skewed numbers:** incomes and loan amounts are strongly right-skewed. The notebook uses a symmetric-log axis in its plots.
- **Second dataset layout:** the code also accepts a similar Kaggle file with columns like `loan_status` (`Approved` / `Rejected`), `cibil_score` and leading spaces in names and values. Column names and values are normalised in `clean()`.

## 5. Pipeline overview

```
loan_data.csv
      │
 load_data()          read the CSV
      │
   clean()            strip spaces, drop ID, target -> Approved/Rejected, Dependents -> number
      │
 add_features()       TotalIncome, LoanToIncome, EMI
      │
  split_xy()          X = features, y = 1 if approved else 0
      │
train_test_split      80% train / 20% test, stratified
      │
 preprocessing        fill missing values, scale numbers, one-hot encode text
      │                (inside a Pipeline, fitted on training data only)
 5 models             5-fold cross-validation + test evaluation
      │
 best model           highest cross-validated ROC AUC
      │
 save                 outputs/ (results, model, plots)
```

## 6. Code reference

### `src/preprocess.py`

| Name | Description |
|---|---|
| `TARGET` | The target column name after cleaning (`Loan_Status`, values `Approved` / `Rejected`) |
| `DEMOGRAPHIC_CANDIDATES` | Personal characteristics (gender, marital status, dependents) compared in an experiment |
| `KEY_FEATURE_CANDIDATES` | The strongest single clue (`Credit_History` or `cibil_score`) |
| `ENGINEERED` | Names of the combined features created by `add_features()` |
| `load_data(path)` | Reads the CSV into a DataFrame |
| `clean(df)` | Normalises names and values, drops the ID, builds the target and converts `Dependents`. Missing values are left alone on purpose |
| `add_features(df)` | Adds `TotalIncome`, `LoanToIncome` and `EMI` when the needed columns exist |
| `split_xy(df)` | Returns the features `X` and the target `y` (1 = approved, 0 = rejected) |
| `make_preprocessor()` | Median fill + scaling for numbers, most-frequent fill + one-hot encoding for text |
| `make_pipeline(classifier)` | Preprocessing and classifier as one object, which prevents data leakage |
| `feature_importance_by_column(pipeline)` | Importance of each original column, with one-hot columns summed back together and scaled to add up to 1 |

### `src/train.py`

| Name | Description |
|---|---|
| `get_models(seed)` | The baseline and four classifiers, ordered from simplest to most complex |
| `fit_and_score(...)` | Cross-validates on the training set, fits the pipeline and returns the test metrics |
| `to_markdown(df)` | Formats a results table as Markdown for the README |
| `main(...)` | Runs the whole workflow and saves the outputs |

**Command-line options**

| Option | Default | Meaning |
|---|---|---|
| `--data_path` | `data/loan_data.csv` | Path to the dataset |
| `--out_dir` | `outputs` | Folder for results, model and plots |
| `--test_size` | `0.2` | Share of data kept for testing |
| `--seed` | `42` | Random seed for reproducible results |

**Files created in `outputs/`:** `results.csv`, `results_extra.csv`, `results.md`, `model.pkl`, `confusion_matrix.png`, `feature_importance.png`.

### `app.py`

A Streamlit app with three tabs:
1. **Predict:** an input for each original column (numbers or drop-downs, defaulting to typical values). The combined features are computed automatically. It shows the predicted decision and the probability of approval.
2. **Data insights:** class balance and the approval rate for each value of a chosen feature.
3. **Model results:** the comparison tables from `outputs/`.

## 7. Modelling and evaluation

### Preprocessing

Missing values are filled **inside** the pipeline (median for numbers, most frequent for text). In cross-validation the fill values are therefore learned from each training fold only, and the test set never influences them. Numbers are scaled and text columns are one-hot encoded.

### Validation

- **Split:** 80% train / 20% test, stratified so both sets keep the same approved/rejected ratio.
- **Cross-validation:** 5-fold stratified on the training set (accuracy, F1 and ROC AUC).
- **Reproducibility:** all random steps use `seed = 42`.
- **Small data:** with about 120 test rows, a single mistake changes accuracy by close to 1 percentage point, so cross-validation scores are the steadier guide.

### Models

| Model | Notes |
|---|---|
| Majority class (always approve) | Baseline. Any real model must beat it |
| Logistic Regression | Simple linear model |
| Decision Tree | Depth limited to 4 and at least 10 samples per leaf, to avoid overfitting |
| Random Forest | 300 trees, at least 3 samples per leaf |
| Gradient Boosting | 100 shallow trees, learning rate 0.05 |

### Metrics

"Approved" is the positive class.

| Metric | Meaning |
|---|---|
| **Accuracy** | Share of all applications classified correctly |
| **Precision** | Of applications predicted approved, how many really were |
| **Recall** | Of the really approved applications, how many were found |
| **F1** | Balance of precision and recall |
| **ROC AUC** | How well the predicted probabilities rank approved above rejected |
| **Wrongly Approved** | Rejected applicants predicted as approved (risky for a lender) |
| **Wrongly Rejected** | Approved applicants predicted as rejected (a lost customer) |

### Model selection

The best model has the highest cross-validated ROC AUC, then the highest CV F1. ROC AUC does not depend on a decision threshold, and it is not fooled by the class imbalance the way accuracy can be. The baseline is excluded.

### Robustness experiments

| Experiment | Question it answers |
|---|---|
| Random Forest without gender, marital status and dependents | Does the model need personal characteristics? A fair model should not |
| Decision Tree using only credit history | How far does the single strongest feature go? |
| Random Forest without credit history | Can the other features replace it? |

## 8. Dashboard

**Start it:**
```bash
python src/train.py --data_path data/loan_data.csv     # creates outputs/model.pkl
streamlit run app.py
```
Open the address shown in the terminal (usually `http://localhost:8501`).

The dashboard needs `data/loan_data.csv` and `outputs/model.pkl`. If either is missing, it shows an error asking you to run the training step. It always shows a warning that the model is for education only.

## 9. Notebook

`notebooks/loan_approval_predictor.ipynb` is self-contained (it does not import from `src/`) and works in Google Colab or Jupyter. Sections:

1. Setup
2. Load the data (in Colab it asks you to upload the CSV)
3. Inspect the data (types, duplicates, missing values)
4. Data cleaning
5. Exploratory data analysis (class balance, approval rate by category, numeric features by status, correlation heatmap)
6. Feature engineering
7. Train/test split and the preprocessing pipeline
8. Model comparison
9. Best model and confusion matrix
10. Feature importance
11. Robustness experiments
12. Save the model and results

## 10. Assumptions and limitations

- The target is the bank's **past decision**, not whether the borrower repaid. The model can therefore copy any bias present in those decisions.
- The dataset is small (about 600 rows), so test scores are noisy and depend on the random split.
- Gender and marital status should not drive a real lending decision. Even when the model works without them, a real system would need fairness testing and legal review.
- Missing values are filled with typical values. This is a simplification, especially for credit history, where a missing value may itself mean something.
- Predicted probabilities have not been calibrated, so they should not be read as exact chances.
- The model must not be used for real lending decisions.

## 11. Troubleshooting

| Problem | Cause and fix |
|---|---|
| `ModuleNotFoundError: No module named 'preprocess'` | Run `python src/train.py` from the project root, and keep `preprocess.py` inside `src/` |
| `FileNotFoundError: ... loan_data.csv` | Put the CSV in `data/` and name it `loan_data.csv`, or pass `--data_path` with the correct path |
| `StopIteration` while cleaning | The file has no `Loan_Status` or `loan_status` column. Check that you downloaded the training file, which includes the target |
| Dashboard says "Data or model not found" | Run `python src/train.py --data_path data/loan_data.csv` first, from the project root |
| `ModuleNotFoundError` for `streamlit` or `sklearn` | Run `pip install -r requirements.txt` |
| Streamlit does not open in Google Colab | Run the dashboard on a local computer, or use the plots from the notebook |

## 12. Future improvements

- Tune hyperparameters with a grid or random search and repeated cross-validation
- Handle class imbalance (for example class weights) and compare thresholds
- Test fairness more fully, for example approval rates by gender and marital status
- Explain single predictions with SHAP values
- Calibrate predicted probabilities
- Deploy the dashboard (for example on Streamlit Community Cloud)
- Add automated tests for the preprocessing functions

## 13. Glossary

| Term | Meaning |
|---|---|
| **Imputation** | Filling missing values with a typical value |
| **One-hot encoding** | Turning each text label into its own 0/1 column so models can use it |
| **Pipeline** | A chain of steps (preprocessing, then model) fitted together, which prevents data leakage |
| **Data leakage** | Letting information from the test data influence training |
| **Stratified split** | A split that keeps the class ratio the same in each part |
| **Cross-validation** | Repeating training and validation on several parts of the data to check the result is stable |
| **ROC AUC** | A score from 0.5 (random guessing) to 1 (perfect) for how well probabilities rank the classes |
| **Baseline** | A simple model that more complex ones should beat |
| **EMI** | Equated monthly instalment: the repayment per month |

---

## 14. Source code

Full source of the project files, exactly as in the repository.

### `src/preprocess.py`

```python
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
```

### `src/train.py`

```python
"""Train and evaluate the loan approval models.

Usage:
    python src/train.py --data_path data/loan_data.csv
"""

import argparse
import os

import joblib
import matplotlib

matplotlib.use("Agg")  # draw plots to files, no window needed
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.tree import DecisionTreeClassifier

from preprocess import (DEMOGRAPHIC_CANDIDATES, KEY_FEATURE_CANDIDATES, add_features, clean,
                        feature_importance_by_column, load_data, make_pipeline, split_xy)

BASELINE = "Majority class (always approve)"


def get_models(seed):
    """Models ordered from simplest to most complex."""
    return {
        BASELINE: DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                                random_state=seed, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.05,
                                                        max_depth=2, random_state=seed),
    }


def fit_and_score(name, clf, X_train, X_test, y_train, y_test, cv):
    """Cross-validate on the training set, then fit and score on the test set.

    'Approved' is the positive class.
    - Wrongly Approved (false positive): a rejected applicant predicted as approved (risky for a lender).
    - Wrongly Rejected (false negative): an approved applicant predicted as rejected (a lost customer).
    """
    pipe = make_pipeline(clf)
    cv_scores = cross_validate(pipe, X_train, y_train, cv=cv,
                               scoring=["accuracy", "f1", "roc_auc"])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    proba = pipe.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    row = {
        "Model": name,
        "CV Accuracy": round(cv_scores["test_accuracy"].mean(), 4),
        "CV F1": round(cv_scores["test_f1"].mean(), 4),
        "CV ROC AUC": round(cv_scores["test_roc_auc"].mean(), 4),
        "Accuracy": round(accuracy_score(y_test, pred), 4),
        "Precision": round(precision_score(y_test, pred, zero_division=0), 4),
        "Recall": round(recall_score(y_test, pred), 4),
        "F1": round(f1_score(y_test, pred), 4),
        "ROC AUC": round(roc_auc_score(y_test, proba), 4),
        "Wrongly Approved": int(fp),
        "Wrongly Rejected": int(fn),
    }
    print(row)
    return row, pipe, pred


def to_markdown(df):
    """Format a table as Markdown so it can be pasted into the README."""
    cols = ["Model"] + list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for name, row in df.astype(object).iterrows():  # astype(object) keeps integers as integers
        lines.append("| " + " | ".join([name] + [str(v) for v in row.values]) + " |")
    return "\n".join(lines)


def main(data_path, out_dir, test_size, seed):
    df = add_features(clean(load_data(data_path)))
    X, y = split_xy(df)
    print("Rows:", len(df), "| Approved share:", round(y.mean(), 3))
    print("Missing values per column:")
    print(X.isna().sum()[X.isna().sum() > 0])

    # Stratified split keeps the approved/rejected ratio the same in train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed)
    print("Train:", X_train.shape, "Test:", X_test.shape)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    rows, fitted, predictions = [], {}, {}
    for name, clf in get_models(seed).items():
        row, pipe, pred = fit_and_score(name, clf, X_train, X_test, y_train, y_test, cv)
        rows.append(row)
        fitted[name], predictions[name] = pipe, pred
    results = pd.DataFrame(rows).set_index("Model")

    # Best model: highest cross-validated ROC AUC, then CV F1 (the baseline is not eligible)
    candidates = results.drop(index=BASELINE)
    best = candidates.sort_values(["CV ROC AUC", "CV F1"], ascending=False).index[0]
    print("\nBest model:", best)

    # Extra experiments (Random Forest), to see what the model relies on
    extra = []
    rf = lambda: RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=seed, n_jobs=-1)
    demographic = [c for c in DEMOGRAPHIC_CANDIDATES if c in X.columns]
    if demographic:
        row, _, _ = fit_and_score(f"Random Forest (without {', '.join(demographic)})", rf(),
                                  X_train.drop(columns=demographic), X_test.drop(columns=demographic),
                                  y_train, y_test, cv)
        extra.append(row)
    key = next((c for c in KEY_FEATURE_CANDIDATES if c in X.columns), None)
    if key:
        row, _, _ = fit_and_score(f"Decision Tree ({key} only)", DecisionTreeClassifier(max_depth=3, random_state=seed),
                                  X_train[[key]], X_test[[key]], y_train, y_test, cv)
        extra.append(row)
        row, _, _ = fit_and_score(f"Random Forest (without {key})", rf(),
                                  X_train.drop(columns=key), X_test.drop(columns=key),
                                  y_train, y_test, cv)
        extra.append(row)
    extra_results = pd.DataFrame(extra).set_index("Model") if extra else pd.DataFrame()

    # Save results, model and plots
    os.makedirs(out_dir, exist_ok=True)
    results.to_csv(os.path.join(out_dir, "results.csv"))
    markdown = to_markdown(results)
    if not extra_results.empty:
        extra_results.to_csv(os.path.join(out_dir, "results_extra.csv"))
        markdown += "\n\nExtra experiments:\n\n" + to_markdown(extra_results)
    with open(os.path.join(out_dir, "results.md"), "w") as f:
        f.write(markdown + "\n")
    joblib.dump(fitted[best], os.path.join(out_dir, "model.pkl"))

    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions[best], labels=[0, 1], display_labels=["Rejected", "Approved"], cmap="Blues")
    plt.title(f"Confusion matrix: {best}")
    plt.savefig(os.path.join(out_dir, "confusion_matrix.png"), dpi=150, bbox_inches="tight")
    plt.close()

    importance = feature_importance_by_column(fitted[best]).head(10)[::-1]
    importance.plot(kind="barh", figsize=(7, 5), title=f"Top 10 features: {best}")
    plt.savefig(os.path.join(out_dir, "feature_importance.png"), dpi=150, bbox_inches="tight")
    plt.close()

    print("\n", results.T)
    if not extra_results.empty:
        print("\n", extra_results.T)
    print(f"\nSaved results, model and plots to {out_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", default="data/loan_data.csv")
    parser.add_argument("--out_dir", default="outputs")
    parser.add_argument("--test_size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(args.data_path, args.out_dir, args.test_size, args.seed)
```

### `app.py`

```python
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
```

### `requirements.txt`

```
pandas
numpy
scikit-learn
matplotlib
seaborn
joblib
streamlit
```

### `.gitignore`

```
# Trained models and generated outputs
*.pkl
outputs/

# Python
__pycache__/
*.pyc
.ipynb_checkpoints/
.venv/
venv/

# OS
.DS_Store
```
