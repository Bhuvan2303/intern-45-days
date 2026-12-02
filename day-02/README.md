# Day 2 — Linear Regression with Gradient Descent

This exercise implements one-feature linear regression using **NumPy** and batch gradient descent. The model, cost, and gradient are written directly; no scikit-learn is used.

## Run

From the repository root:

```bash
python3 day-02/linear_regression.py
```

The script prints the learned intercept and slope, checks that cost decreases at every epoch for the chosen learning rate, and saves:

- `cost_curve.png` — training cost over 2,000 epochs (log scale)
- `regression_fit.png` — illustrative observations and the fitted line

Dependencies: Python 3, NumPy, and Matplotlib.

## Model and update

The hypothesis is `ŷ = θ₀ + θ₁x`. With an intercept column added to the design matrix, the implementation uses the half-mean-squared-error objective:

```text
J(θ) = (1 / 2m) Σᵢ (Xᵢθ − yᵢ)²
∇J(θ) = Xᵀ(Xθ − y) / m
θ := θ − α∇J(θ)
```

Here, `m` is the number of observations and `α` is the learning rate. Each epoch computes predictions, errors, the vectorized gradient, and a parameter update. The cost is recorded after every update so convergence can be inspected.

## Data and interpretation

The script uses a small **fixed illustrative dataset** so the result is repeatable and the exercise stays focused on implementing the algorithm. The example labels are not real student records and should not be interpreted as evidence about study time or academic performance.

A decreasing cost shows that the selected updates are improving the training objective on this example. It does not by itself establish that the model generalizes to new data. The learning rate and number of epochs affect convergence; a learning rate that is too large can make cost diverge, while one that is too small can make progress slow.

## Day 2 takeaways

- Add a column of ones to represent the intercept in matrix form.
- Use matrix multiplication to compute predictions and the gradient for all observations.
- Gradient descent repeatedly adjusts parameters in the negative-gradient direction.
- Plotting the cost history makes training behavior visible and helps catch unstable updates.
