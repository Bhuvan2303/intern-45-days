"""Day 4: compare a decision tree and random forest with leakage-safe splits.

Dataset: the real Iris dataset bundled with scikit-learn. Hyperparameters are
selected by 5-fold CV on the training split, model family is selected by the
validation split, and the held-out test split is evaluated once at the end.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
OUT_DIR = Path(__file__).resolve().parent


def main() -> None:
    iris = load_iris()
    X, y = iris.data, iris.target

    # 20% test, then 25% of the remaining 80% for validation -> 60/20/20.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=RANDOM_STATE
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    candidates = {
        "Decision Tree": (
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            {
                "max_depth": [None, 2, 3, 4, 5],
                "min_samples_leaf": [1, 2, 3],
                "criterion": ["gini", "entropy"],
            },
        ),
        "Random Forest": (
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
            {
                "n_estimators": [100, 200],
                "max_depth": [None, 3, 5],
                "min_samples_leaf": [1, 2],
                "max_features": ["sqrt"],
            },
        ),
    }

    searches: dict[str, GridSearchCV] = {}
    rows: list[dict[str, object]] = []
    for name, (estimator, parameter_grid) in candidates.items():
        search = GridSearchCV(
            estimator=estimator,
            param_grid=parameter_grid,
            scoring="accuracy",
            cv=cv,
            n_jobs=-1,
            refit=True,
            error_score="raise",
        )
        search.fit(X_train, y_train)
        validation_accuracy = accuracy_score(y_val, search.best_estimator_.predict(X_val))
        searches[name] = search
        rows.append(
            {
                "model": name,
                "cv_mean_accuracy": float(search.best_score_),
                "validation_accuracy": float(validation_accuracy),
                "best_parameters": json.dumps(search.best_params_, sort_keys=True),
            }
        )

    # Choose by validation accuracy; use CV mean as a tie-breaker.
    selected_name = max(
        rows,
        key=lambda row: (row["validation_accuracy"], row["cv_mean_accuracy"]),
    )["model"]
    selected_search = searches[str(selected_name)]

    # Refit only the selected, already-tuned model on train + validation.
    X_final = np.concatenate((X_train, X_val), axis=0)
    y_final = np.concatenate((y_train, y_val), axis=0)
    final_model = clone(selected_search.best_estimator_)
    final_model.fit(X_final, y_final)

    # The untouched test set is used once, after every model choice is complete.
    test_predictions = final_model.predict(X_test)
    test_accuracy = accuracy_score(y_test, test_predictions)

    # Save a compact comparison table.
    with (OUT_DIR / "model_comparison.csv").open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=["model", "cv_mean_accuracy", "validation_accuracy", "best_parameters"],
        )
        writer.writeheader()
        writer.writerows(rows)

    # Compare CV means and validation scores; the test score is not used for selection.
    labels = [str(row["model"]) for row in rows]
    cv_scores = [float(row["cv_mean_accuracy"]) for row in rows]
    val_scores = [float(row["validation_accuracy"]) for row in rows]
    positions = np.arange(len(labels))
    width = 0.34
    fig, ax = plt.subplots(figsize=(8, 5))
    bars_cv = ax.bar(positions - width / 2, cv_scores, width, label="5-fold CV mean")
    bars_val = ax.bar(positions + width / 2, val_scores, width, label="Validation")
    ax.bar_label(bars_cv, fmt="%.3f", padding=3, fontsize=9)
    ax.bar_label(bars_val, fmt="%.3f", padding=3, fontsize=9)
    ax.set_xticks(positions, labels)
    ax.set_ylim(0.0, 1.25)
    ax.set_ylabel("Accuracy")
    ax.set_title("Decision Tree vs Random Forest")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "model_comparison.png", dpi=160)
    plt.close(fig)

    # Confusion matrix for the single model chosen before the held-out test.
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        test_predictions,
        display_labels=iris.target_names,
        cmap="Blues",
        colorbar=False,
        ax=ax,
    )
    ax.set_title(f"Held-out Test Confusion Matrix — {selected_name}")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "test_confusion_matrix.png", dpi=160)
    plt.close(fig)

    print(f"Dataset: Iris ({len(y)} examples, {X.shape[1]} features, {len(iris.target_names)} classes)")
    print(f"Split sizes: train={len(y_train)}, validation={len(y_val)}, test={len(y_test)}")
    for row in rows:
        print(
            f"{row['model']}: CV mean={row['cv_mean_accuracy']:.3f}, "
            f"validation={row['validation_accuracy']:.3f}, "
            f"best_params={row['best_parameters']}"
        )
    print(f"Selected using validation: {selected_name}")
    print(f"Held-out test accuracy (evaluated once): {test_accuracy:.3f}")
    print("Test classification report:")
    print(classification_report(y_test, test_predictions, target_names=iris.target_names, zero_division=0))
    print(f"Saved comparison table and plots in {OUT_DIR}")


if __name__ == "__main__":
    main()
