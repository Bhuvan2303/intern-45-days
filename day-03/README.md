# Day 3 — Logistic Regression from Scratch

This project implements binary logistic regression with NumPy and batch gradient descent, then plots the decision boundary on a small fixed illustrative dataset. **scikit-learn is not used.**

## Run

From the repository root:

```bash
python3 day-03/logistic_regression.py
```

The script prints the training cost, training-set accuracy, and learned parameters. It generates:

- `cost_curve.png` — binary cross-entropy objective over training epochs
- `decision_boundary.png` — the `p(class 1) = 0.5` boundary and the two classes

Dependencies: Python 3, NumPy, and Matplotlib.

## How it works

For features `x`, the model first computes a linear score `z = θ₀ + θ₁x₁ + θ₂x₂`. The sigmoid converts that score into a probability between 0 and 1:

```text
σ(z) = 1 / (1 + exp(−z))
```

The prediction is class 1 when the probability is at least 0.5; otherwise it is class 0. The model minimizes binary cross-entropy with batch gradient descent. A small L2 penalty on the feature weights (not the intercept) keeps the parameters finite and is included in both the objective and gradient.

The decision boundary is the set of points where `σ(z) = 0.5`, equivalently `z = 0`. With two features, this is a straight line.

## Data and limitations

The fixed coordinates and labels are **illustrative toy data**, included to make the implementation and plot deterministic. They are not real measurements and should not be used to make claims about people or a real population. Accuracy shown is training-set accuracy only; it is not a measure of performance on new data.
