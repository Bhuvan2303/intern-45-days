"""Day 3: binary logistic regression implemented from scratch with NumPy.

A small fixed illustrative dataset is used so the experiment is deterministic.
The training code does not use scikit-learn.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


# Two illustrative features and binary labels. These are toy values, not
# measurements about real people or a real-world population.
X_RAW = np.array(
    [
        [1.0, 1.0], [1.5, 2.0], [2.0, 1.2], [2.5, 2.3], [3.0, 2.5], [3.2, 3.1],
        [3.0, 3.5], [3.5, 3.0], [4.0, 4.0], [4.3, 3.5], [4.5, 4.5], [3.2, 3.4],
    ],
    dtype=float,
)
y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1], dtype=float)


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid, applied elementwise."""
    result = np.empty_like(z, dtype=float)
    positive = z >= 0
    result[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    result[~positive] = exp_z / (1.0 + exp_z)
    return result


def binary_cross_entropy_cost(
    X: np.ndarray,
    y: np.ndarray,
    theta: np.ndarray,
    regularization: float = 0.1,
) -> float:
    """Mean binary cross-entropy plus L2 penalty (excluding the bias)."""
    logits = X @ theta
    # logaddexp form is stable even when logits are large in magnitude.
    data_loss = np.mean(np.logaddexp(0.0, logits) - y * logits)
    penalty = (regularization / (2 * len(y))) * (theta[1:] @ theta[1:])
    return float(data_loss + penalty)


def train_logistic_regression(
    X: np.ndarray,
    y: np.ndarray,
    learning_rate: float = 0.1,
    epochs: int = 5_000,
    regularization: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit binary logistic-regression parameters using batch gradient descent."""
    if X.ndim != 2 or y.ndim != 1 or X.shape[0] != y.shape[0]:
        raise ValueError("X must be 2-D and have the same number of rows as y")
    if len(y) == 0:
        raise ValueError("Training data must not be empty")
    if not np.all(np.isin(y, [0.0, 1.0])):
        raise ValueError("Labels must be binary values 0 or 1")
    if learning_rate <= 0 or epochs <= 0 or regularization < 0:
        raise ValueError("learning_rate and epochs must be positive; regularization nonnegative")

    m, n_features = X.shape
    theta = np.zeros(n_features, dtype=float)
    cost_history = np.empty(epochs + 1, dtype=float)
    cost_history[0] = binary_cross_entropy_cost(X, y, theta, regularization)

    for epoch in range(epochs):
        probabilities = sigmoid(X @ theta)
        gradient = (X.T @ (probabilities - y)) / m
        # L2 penalty applies to feature weights, not the intercept theta[0].
        gradient[1:] += (regularization / m) * theta[1:]
        theta -= learning_rate * gradient
        cost_history[epoch + 1] = binary_cross_entropy_cost(X, y, theta, regularization)

    return theta, cost_history


def main() -> None:
    # Add a leading column of ones so theta[0] is the intercept/bias.
    X = np.column_stack((np.ones(len(X_RAW)), X_RAW))
    theta, costs = train_logistic_regression(X, y)
    probabilities = sigmoid(X @ theta)
    predictions = (probabilities >= 0.5).astype(int)
    accuracy = float(np.mean(predictions == y))

    assert costs[-1] < costs[0], "Training should reduce binary cross-entropy"
    assert np.all(np.diff(costs) <= 1e-12), "Cost should not increase for this learning rate"

    out_dir = Path(__file__).resolve().parent

    # Plot the full objective history, including its value before training.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(np.arange(len(costs)), costs, color="#2563eb", linewidth=2)
    ax.set(title="Logistic Regression: Cost per Epoch", xlabel="Epoch",
           ylabel="Regularized binary cross-entropy")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_dir / "cost_curve.png", dpi=160)
    plt.close(fig)

    # Visualize p(y=1|x)=0.5 as the decision boundary.
    padding = 0.5
    f1_min, f1_max = X_RAW[:, 0].min() - padding, X_RAW[:, 0].max() + padding
    f2_min, f2_max = X_RAW[:, 1].min() - padding, X_RAW[:, 1].max() + padding
    grid_f1, grid_f2 = np.meshgrid(
        np.linspace(f1_min, f1_max, 250), np.linspace(f2_min, f2_max, 250)
    )
    grid = np.column_stack(
        (np.ones(grid_f1.size), grid_f1.ravel(), grid_f2.ravel())
    )
    probability_grid = sigmoid(grid @ theta).reshape(grid_f1.shape)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.contourf(
        grid_f1, grid_f2, probability_grid,
        levels=[0.0, 0.5, 1.0],
        colors=["#dbeafe", "#fee2e2"], alpha=0.8,
    )
    ax.contour(grid_f1, grid_f2, probability_grid, levels=[0.5],
               colors=["#111827"], linewidths=2)
    for label, color, marker, name in [
        (0, "#2563eb", "o", "Class 0"),
        (1, "#dc2626", "^", "Class 1"),
    ]:
        mask = y == label
        ax.scatter(X_RAW[mask, 0], X_RAW[mask, 1], c=color, marker=marker,
                   edgecolors="white", linewidths=0.7, s=75, label=name, zorder=3)
    ax.set(title="Logistic Regression Decision Boundary (p = 0.5)",
           xlabel="Feature 1", ylabel="Feature 2")
    ax.legend()
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_dir / "decision_boundary.png", dpi=160)
    plt.close(fig)

    print(f"Training complete: {len(costs) - 1:,} epochs")
    print(f"Cost: {costs[0]:.6f} -> {costs[-1]:.6f}")
    print(f"Training accuracy on toy data: {accuracy:.1%}")
    print(f"Parameters (bias, weights): {np.array2string(theta, precision=4)}")
    print(f"Saved plots: {out_dir / 'cost_curve.png'} and {out_dir / 'decision_boundary.png'}")


if __name__ == "__main__":
    main()
