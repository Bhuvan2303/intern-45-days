# Day 2 — Linear Regression and Gradient Descent

## What I implemented

A one-feature linear regression model in NumPy, trained from scratch with batch gradient descent. The training code does not use scikit-learn. The experiment uses a small fixed illustrative dataset for reproducibility.

## Core equations

```text
ŷ = θ₀ + θ₁x
J(θ) = (1 / 2m) Σᵢ (ŷᵢ − yᵢ)²
θ := θ − α · ∇J(θ)
```

`θ₀` is the intercept, `θ₁` is the slope, `m` is the number of examples, and `α` is the learning rate. In matrix form, the script adds a column of ones for the intercept and computes the gradient with `X.T @ errors / m`.

## What to observe

- The cost curve should trend downward as the parameters improve.
- A very large learning rate can overshoot and make training unstable; a very small one can make convergence slow.
- A lower training cost shows fit to this example, not guaranteed performance on new data.

## Files

- [`day-02/linear_regression.py`](day-02/linear_regression.py) — NumPy implementation and plotting code.
- [`day-02/README.md`](day-02/README.md) — run instructions and explanation.
- `day-02/cost_curve.png` — cost versus epoch.
- `day-02/regression_fit.png` — data and fitted line.
