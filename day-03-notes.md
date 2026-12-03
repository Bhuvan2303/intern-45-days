# Day 3 — Logistic Regression

## Implementation

Built binary logistic regression from scratch using NumPy batch gradient descent. The model uses a bias term, computes class probabilities with the sigmoid function, minimizes binary cross-entropy, and plots the decision boundary on two features. No scikit-learn is used.

## Key ideas

- A linear score `z = θ₀ + θ₁x₁ + θ₂x₂` can be converted to a probability with `σ(z) = 1 / (1 + exp(−z))`.
- A 0.5 probability threshold gives a binary prediction.
- Binary cross-entropy measures the error between predicted probabilities and binary labels.
- Gradient descent updates model parameters using the gradient of the loss.
- The decision boundary is where the predicted probability is 0.5; for two features, it is a line.

## Caution

The script uses small fixed illustrative data to demonstrate the algorithm. Reported accuracy is only on this toy training set and does not establish real-world performance.

## Files

- [`day-03/logistic_regression.py`](day-03/logistic_regression.py) — NumPy implementation and plot generation.
- [`day-03/README.md`](day-03/README.md) — equations, run instructions, and limitations.
- `day-03/cost_curve.png` — objective versus epoch.
- `day-03/decision_boundary.png` — fitted 0.5 probability boundary.
