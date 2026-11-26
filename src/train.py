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
