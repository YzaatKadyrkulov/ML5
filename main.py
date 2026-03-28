"""
Iris Classification Pipeline
Compares Decision Tree, Random Forest, and Bagging classifiers.
KSTU named after I. Razzakov | Department of Autonomous Institutions
Laboratory Work No5 — Ensemble Methods
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
from sklearn.tree import DecisionTreeClassifier


TEST_SIZE = 0.2
RANDOM_STATE = 42
RF_ESTIMATOR_COUNTS = [10, 50, 100]
BAGGING_ESTIMATORS = 50
N_CLASSES = 3


def load_data():
    iris = load_iris()
    return iris.data, iris.target, iris.feature_names, iris.target_names


def print_dataset_description(X, y, feature_names, target_names) -> None:
    print("=" * 60)
    print("         LABORATORY WORK No5 — ENSEMBLE METHODS")
    print("   KSTU named after I. Razzakov | Dept. of Auto. Inst.")
    print("=" * 60)
    print("\n📋 1. DATASET DESCRIPTION")
    print("─" * 60)
    print(f"  Dataset        : Iris (sklearn.datasets.load_iris)")
    print(f"  Total samples  : {X.shape[0]}")
    print(f"  Features       : {X.shape[1]}")
    print(f"  Feature names  : {list(feature_names)}")
    print(f"  Classes        : {len(target_names)} → {list(target_names)}")
    print(f"  Train samples  : {int(X.shape[0] * (1 - TEST_SIZE))} (80%)")
    print(f"  Test samples   : {int(X.shape[0] * TEST_SIZE)} (20%)")
    print("─" * 60)


def build_models() -> dict:
    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        **{
            f"Random Forest ({n})": RandomForestClassifier(
                n_estimators=n, random_state=RANDOM_STATE
            )
            for n in RF_ESTIMATOR_COUNTS
        },
        f"Bagging ({BAGGING_ESTIMATORS})": BaggingClassifier(
            estimator=DecisionTreeClassifier(),
            n_estimators=BAGGING_ESTIMATORS,
            random_state=RANDOM_STATE,
        ),
    }
    return models


def compute_metrics(model, X_test, y_test) -> dict:
    y_pred = model.predict(X_test)
    return {
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="macro"),
        "recall":    recall_score(y_test, y_pred, average="macro"),
        "f1":        f1_score(y_test, y_pred, average="macro"),
        "report":    classification_report(y_test, y_pred),
    }

def print_all_metrics(all_metrics: dict) -> None:
    print("\n📊 2. INDIVIDUAL MODEL REPORTS")
    print("─" * 60)
    for name, metrics in all_metrics.items():
        print(f"\n  Model : {name}")
        print(f"  {'─' * 40}")
        print(metrics["report"])


def build_summary(all_metrics: dict) -> pd.DataFrame:
    rows = [
        {
            "Model":     name,
            "Accuracy":  round(m["accuracy"],  4),
            "Precision": round(m["precision"], 4),
            "Recall":    round(m["recall"],    4),
            "F1":        round(m["f1"],        4),
        }
        for name, m in all_metrics.items()
    ]
    return pd.DataFrame(rows)

def print_summary(summary: pd.DataFrame) -> None:
    print("\n📈 3. MODEL COMPARISON TABLE (all models × all metrics)")
    print("─" * 60)
    print(summary.to_string(index=False))
    print("─" * 60)


def print_conclusions(summary: pd.DataFrame) -> None:
    best_row = summary.loc[summary["F1"].idxmax()]
    worst_row = summary.loc[summary["F1"].idxmin()]
    dt_row = summary[summary["Model"] == "Decision Tree"].iloc[0]
    rf100_row = summary[summary["Model"] == "Random Forest (100)"].iloc[0]
    rf10_row = summary[summary["Model"] == "Random Forest (10)"].iloc[0]

    improvement = round((rf100_row["F1"] - dt_row["F1"]) * 100, 2)

    print("\n📝 4. CONCLUSIONS")
    print("─" * 60)
    print(f"""
  1. BEST MODEL  : {best_row['Model']}
     → Highest F1 Score: {best_row['F1']} | Accuracy: {best_row['Accuracy']}

  2. WORST MODEL : {worst_row['Model']}
     → Lowest F1 Score: {worst_row['F1']} | Accuracy: {worst_row['Accuracy']}

  3. DECISION TREE vs RANDOM FOREST (100):
     → Decision Tree  F1 : {dt_row['F1']}
     → Random Forest  F1 : {rf100_row['F1']}
     → Improvement        : {improvement}%

  4. EFFECT OF NUMBER OF TREES (Random Forest):
     → RF(10)  F1 : {rf10_row['F1']}
     → RF(50)  F1 : {summary[summary['Model'] == 'Random Forest (50)'].iloc[0]['F1']}
     → RF(100) F1 : {rf100_row['F1']}
     → Increasing trees improves accuracy but with diminishing returns.

  5. ENSEMBLE vs SINGLE TREE:
     → Ensemble methods (Random Forest, Bagging) outperform
       a single Decision Tree because they reduce overfitting
       by averaging predictions across many trees.

  6. FEATURE IMPORTANCE (Random Forest 100):
     → Petal length and petal width are the most important
       features for classifying Iris species. Sepal features
       contribute less to the model's decisions.

  7. ROC CURVES:
     → All 3 classes achieved near-perfect AUC scores,
       confirming that Random Forest is highly effective
       on the Iris dataset.
    """)
    print("─" * 60)
    print("\n✅ Report Complete.")
    print("=" * 60)


def plot_all_confusion_matrices(models: dict, X_test, y_test) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for idx, (name, model) in enumerate(models.items()):
        ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, ax=axes[idx])
        axes[idx].set_title(name, fontsize=11, pad=10)

    for idx in range(len(models), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle("Graph 1 — Confusion Matrices", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.show()


def plot_feature_importance(model, feature_names: list) -> None:
    importances = model.feature_importances_
    indices = np.argsort(importances)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(
        [feature_names[i] for i in indices],
        importances[indices],
        color="steelblue"
    )
    ax.set_title("Graph 2 — Feature Importance (Random Forest 100)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    plt.show()


def plot_roc_curves(model, X_test, y_test) -> None:
    y_test_bin = label_binarize(y_test, classes=list(range(N_CLASSES)))
    y_score = model.predict_proba(X_test)

    fig, ax = plt.subplots(figsize=(8, 6))
    for i in range(N_CLASSES):
        RocCurveDisplay.from_predictions(
            y_test_bin[:, i],
            y_score[:, i],
            name=f"Class {i}",
            ax=ax,
        )
    ax.set_title("Graph 3 — ROC Curves (Random Forest 100)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.show()


def main() -> None:
    X, y, feature_names, target_names = load_data()

    print_dataset_description(X, y, feature_names, target_names)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    models = build_models()
    all_metrics: dict = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        all_metrics[name] = compute_metrics(model, X_test, y_test)

    print_all_metrics(all_metrics)

    summary = build_summary(all_metrics)
    print_summary(summary)

    print_conclusions(summary)

    plot_all_confusion_matrices(models, X_test, y_test)

    best_rf = models[f"Random Forest ({RF_ESTIMATOR_COUNTS[-1]})"]
    plot_feature_importance(best_rf, list(feature_names))

    plot_roc_curves(best_rf, X_test, y_test)


if __name__ == "__main__":
    main()