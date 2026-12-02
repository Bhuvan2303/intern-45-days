"""Day 2: one-feature linear regression trained with batch gradient descent.

The small, fixed dataset below is illustrative practice data; it is not an
empirical study. The model and gradients are implemented with NumPy only.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# Deterministic toy measurements (hours studied, illustrative quiz score).
# A fixed dataset makes the run repeatable and keeps this exercise focused on
# the gradient-descent implementation rather than data collection.
x = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=float)
y = np.array([3.2, 4.9, 7.3, 8.6, 11.2, 12.5, 15.1, 16.3], dtype=float)


def mean_squared_cost(X: np.ndarray, y: np.ndarray, theta: np.ndarray) -> float:
    """Return J(theta) = (1 / 2m) * sum((X theta - y) ** 2)."""
    errors = X @ theta - y
    return float((errors @ errors) / (2 * len(y)))


def gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    learning_rate: float = 0.03,
    epochs: int = 2_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit parameters with batch gradient descent; return theta and cost history."""
    if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
        raise ValueError("X must be 2-D and have the same number of rows as y")
    if len(y) == 0:
        raise ValueError("Training data must not be empty")
    if learning_rate <= 0 or epochs <= 0:
        raise ValueError("learning_rate and epochs must be positive")

    m, n_features = X.shape
    theta = np.zeros(n_features, dtype=float)
    cost_history = np.empty(epochs + 1, dtype=float)
    cost_history[0] = mean_squared_cost(X, y, theta)

    for epoch in range(epochs):
        errors = X @ theta - y
        gradient = (X.T @ errors) / m
        theta -= learning_rate * gradient
        cost_history[epoch + 1] = mean_squared_cost(X, y, theta)

    return theta, cost_history


def main() -> None:
    # The first column is the intercept feature (x_0 = 1); the second is x.
    X = np.column_stack((np.ones_like(x), x))
    theta, costs = gradient_descent(X, y)
    predictions = X @ theta

    assert costs[-1] < costs[0], "Training should reduce the cost"
    assert np.all(np.diff(costs) <= 1e-12), "Cost should not increase for this learning rate"

    out_dir = Path(__file__).resolve().parent

    # Include the initial cost at epoch 0, followed by the cost after every update.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(np.arange(len(costs)), costs, color="#2563eb", linewidth=2)
    ax.set(title="Gradient Descent: Cost per Epoch", xlabel="Epoch", ylabel="Cost J(theta)")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "cost_curve.png", dpi=160)
    plt.close(fig)

    # A second plot shows the fitted line against the illustrative observations.
    order = np.argsort(x)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(x, y, color="#111827", label="Illustrative data", zorder=3)
    ax.plot(x[order], predictions[order], color="#d97706", linewidth=2,
            label="Fitted line")
    ax.set(title="One-Feature Linear Regression", xlabel="Study hours (toy input)",
           ylabel="Illustrative score")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "regression_fit.png", dpi=160)
    plt.close(fig)

    print(f"Training complete: {len(costs) - 1:,} epochs")
    print(f"Intercept (theta_0): {theta[0]:.4f}")
    print(f"Slope     (theta_1): {theta[1]:.4f}")
    print(f"Cost: {costs[0]:.6f} -> {costs[-1]:.6f}")
    print(f"Saved plots: {out_dir / 'cost_curve.png'} and {out_dir / 'regression_fit.png'}")


if __name__ == "__main__":
    main()
