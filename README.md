# Loan_Approval_Predictor
# Loan Approval Predictor

## Internship Details

- **Intern ID:** CIS69
- **Full Name:** Avni Singh
- **No. of Weeks:** 1 week
- **Project Name:** Loan Approval Predictor
- **Project Scope:** Predict whether a loan application is approved from applicant and loan details, covering data cleaning, EDA and visualization, feature engineering, comparison of several models against a baseline, evaluation with cross-validation, robustness experiments, and an interactive prediction dashboard.

## Overview

A binary classification project. Given an applicant's details (income, loan amount, loan term, credit history, education, property area and more), the model predicts whether the loan was **approved** or **rejected**. Four models are compared with cross-validation against a "always approve" baseline, and extra experiments check what the model relies on, including whether it needs personal characteristics such as gender and marital status.

> **Disclaimer:** This is an educational project. The model imitates past approval decisions in one small dataset. It does not measure whether a person can repay a loan, and it must not be used for real lending decisions.

## Dataset

The [Loan Prediction Problem Dataset](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset) (Kaggle): about 614 loan applications with 12 input columns and the outcome `Loan_Status` (`Y` = approved, `N` = rejected). About 69% of the applications were approved.

| Column | Description |
|---|---|
| `Loan_ID` | Application ID (dropped, no information) |
| `Gender`, `Married`, `Dependents` | Personal details |
| `Education`, `Self_Employed` | Education level and employment type |
| `ApplicantIncome`, `CoapplicantIncome` | Monthly income of the applicant and co-applicant |
| `LoanAmount`, `Loan_Amount_Term` | Loan amount (in thousands) and term (in months) |
| `Credit_History` | 1 if the applicant meets credit guidelines, else 0 |
| `Property_Area` | Urban, Semiurban or Rural |
| `Loan_Status` | Target: approved or rejected |

Download the training CSV, rename it `loan_data.csv`, and put it in the `data/` folder. Several columns contain missing values, which are handled in the model pipeline.

## Approach

1. **Cleaning:** strip spaces, drop the ID column, convert the target to `Approved` / `Rejected`, and turn `Dependents` (`3+`) into a number.
2. **Missing values:** filled inside the scikit-learn pipeline (median for numbers, most frequent for text), so the test data never influences the fill values.
3. **Exploratory analysis:** class balance, approval rate by category, numeric features by loan status, correlation heatmap.
4. **Feature engineering:** `TotalIncome`, `LoanToIncome` and `EMI` (monthly repayment).
5. **Split and validation:** stratified 80/20 train/test split, plus 5-fold cross-validation on the training set. The dataset is small, so cross-validation scores are the steadier guide.
6. **Models:** a majority-class baseline, Logistic Regression, Decision Tree, Random Forest and Gradient Boosting.
7. **Model selection:** the best model has the highest cross-validated ROC AUC, then CV F1.
8. **Robustness experiments:** Random Forest without gender, marital status and dependents; a Decision Tree using only credit history; and Random Forest without credit history.

## Results

Test set: 20% of the data (123 applications: 85 approved, 38 rejected). Positive class = approved. The `CV` columns come from 5-fold cross-validation on the training set and are the steadier guide, because the test set is small. The best model (**Random Forest**) has the highest cross-validated ROC AUC.

| Model | CV Accuracy | CV F1 | CV ROC AUC | Accuracy | Precision | Recall | F1 | ROC AUC | Wrongly Approved | Wrongly Rejected |
|---|---|---|---|---|---|---|---|---|---|---|
| Majority class (always approve) | 0.6864 | 0.8140 | 0.5000 | 0.6911 | 0.6911 | 1.0000 | 0.8173 | 0.5000 | 38 | 0 |
| Logistic Regression | 0.7962 | 0.8684 | 0.7322 | 0.8618 | 0.8400 | 0.9882 | 0.9081 | 0.8703 | 16 | 1 |
| Decision Tree | 0.7636 | 0.8381 | 0.7204 | 0.8699 | 0.8791 | 0.9412 | 0.9091 | 0.8526 | 11 | 5 |
| **Random Forest** | 0.7921 | 0.8654 | **0.7769** | 0.8780 | 0.8646 | 0.9765 | 0.9171 | 0.8659 | 13 | 2 |
| Gradient Boosting | 0.8023 | 0.8702 | 0.7531 | 0.8618 | 0.8617 | 0.9529 | 0.9050 | 0.8774 | 13 | 4 |

**Robustness experiments**

| Model | CV Accuracy | CV ROC AUC | Test Accuracy | Wrongly Approved | Wrongly Rejected |
|---|---|---|---|---|---|
| Random Forest (all features) | 0.7921 | 0.7769 | 0.8780 | 13 | 2 |
| Random Forest (without Gender, Married, Dependents) | 0.8003 | 0.7822 | 0.8943 | 11 | 2 |
| Decision Tree (Credit_History only) | 0.7983 | 0.6892 | 0.8537 | 17 | 1 |
| Random Forest (without Credit_History) | 0.6823 | 0.5857 | 0.7154 | 30 | 5 |

**Feature importance (Random Forest):** `Credit_History` is the top feature (about 30% of the importance). The next ones are `LoanToIncome`, `ApplicantIncome`, `TotalIncome`, `EMI` and `LoanAmount` (each about 8 to 10%), then `CoapplicantIncome`, `Property_Area`, `Dependents` and `Married`.

## Key findings

- **Baseline:** always predicting "approved" already gives 68.6% cross-validated accuracy (69.1% on the test set), because about 69% of applications were approved. The models improve on this by roughly 8 to 12 percentage points, reaching 76% to 80% CV accuracy.
- **Best model:** Random Forest, with the highest cross-validated ROC AUC (0.777). The four models are close, though. Gradient Boosting has the highest CV accuracy (80.2%) and Logistic Regression is within 1 point of it, so the differences between them are small on a dataset this size.
- **Credit history is the key feature:** it has by far the highest importance (about 30%). A Decision Tree using only `Credit_History` reaches 79.8% CV accuracy, almost the same as the full models, and without `Credit_History` the Random Forest falls to 68.2% CV accuracy, no better than always predicting "approved". The other features add little accuracy on top of it.
- **Personal characteristics are not needed:** removing gender, marital status and dependents did not hurt the model (CV accuracy 80.0% vs 79.2%, CV ROC AUC 0.782 vs 0.777). The difference is within the noise, so the safer conclusion is that the model works equally well without them, which is the better choice for a fair lending model.
- **Test scores are higher than CV scores:** test accuracy is 86% to 88% while CV accuracy is 76% to 80%. With only 123 test applications this gap is most likely the luck of one split, so the cross-validation numbers are the more realistic estimate.

## Limitations

- The dataset is small (about 600 rows), so test-set scores are noisy and can change with a different random split.
- The target is the bank's past decision, not whether the borrower repaid, so the model can copy any bias in those past decisions.
- Columns such as gender and marital status should not drive a real lending decision. The experiments check how much the model depends on them.
- Missing values (for example in credit history, where 50 of 614 values are missing) are filled with typical values, which is a simplification.
- The model leans towards approving. The Random Forest wrongly approved 13 of the 38 rejected test applications (about 34%), which is the risky mistake for a lender. A real system would need to tune the decision threshold for this.

## How to run

```bash
pip install -r requirements.txt
python src/train.py --data_path data/loan_data.csv
```

This trains the models, prints the results, and saves `outputs/results.csv`, `outputs/results_extra.csv`, `outputs/results.md`, `outputs/model.pkl`, `outputs/confusion_matrix.png` and `outputs/feature_importance.png`.

## Dashboard

An interactive Streamlit app with three tabs: **Predict** (enter applicant details and see the predicted decision and probability), **Data insights** (class balance and approval rate by any category), and **Model results**.

```bash
streamlit run app.py
```

Run the training step first, because the dashboard loads the saved model from `outputs/`.

## Project structure

```
loan-approval-predictor/
├── data/
│   └── loan_data.csv
├── app.py                 (Streamlit dashboard)
├── notebooks/
│   └── loan_approval_predictor.ipynb
├── src/
│   ├── preprocess.py      (cleaning, features, pipeline helpers)
│   └── train.py           (training and evaluation)
├── requirements.txt
├── DOCUMENTATION.md
└── README.md
```

See [DOCUMENTATION.md](DOCUMENTATION.md) for the full documentation and source code.

## Tools

Python, Pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Streamlit, Google Colab
