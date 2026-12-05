# Implementation of Logistic Regression Using Gradient Descent

## AIM:

To write a program to implement Logistic Regression Using Gradient Descent.

## Equipments Required:

1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm

1. Import `numpy` and `matplotlib.pyplot`, prepare a binary classification dataset, and standardize features so gradient descent converges smoothly.
2. Define the sigmoid activation function $\sigma(z) = \frac{1}{1 + e^{-z}}$ and binary cross-entropy (log loss) cost function $J(w, b)$.
3. Compute the gradients of the cost function with respect to weights $w$ and bias $b$, and iteratively update parameters using $w := w - \alpha \frac{\partial J}{\partial w}$ and $b := b - \alpha \frac{\partial J}{\partial b}$ over `epochs` iterations.
4. Make predictions using a threshold (typically `0.5`) on predicted probabilities, evaluate accuracy, and inspect cost convergence.

## Program:

```python
"""
Program to implement the Logistic Regression Using Gradient Descent.
Developed by:
RegisterNumber:
"""

import numpy as np

# Generate a synthetic binary classification dataset
np.random.seed(42)
n_samples = 200
X = np.random.randn(n_samples, 2)
true_w = np.array([2.0, -1.5])
true_b = 0.5
logits = X @ true_w + true_b
probs = 1 / (1 + np.exp(-logits))
y = (probs >= 0.5).astype(int)

# Standardize features for stable gradient descent convergence
mean = X.mean(axis=0)
std = X.std(axis=0)
X_scaled = (X - mean) / std


def sigmoid(z):
    z_clipped = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z_clipped))


def compute_loss(y_true, y_pred_prob):
    eps = 1e-15
    y_pred_prob = np.clip(y_pred_prob, eps, 1 - eps)
    return -np.mean(
        y_true * np.log(y_pred_prob) + (1 - y_true) * np.log(1 - y_pred_prob)
    )


def fit_logistic_regression_gd(X_data, y_data, lr=0.1, epochs=1000):
    m, n = X_data.shape
    weights = np.zeros(n)
    bias = 0.0
    loss_history = []

    for _ in range(epochs):
        linear_model = X_data @ weights + bias
        y_hat = sigmoid(linear_model)

        dw = (1.0 / m) * (X_data.T @ (y_hat - y_data))
        db = (1.0 / m) * np.sum(y_hat - y_data)

        weights -= lr * dw
        bias -= lr * db

        loss_history.append(compute_loss(y_data, y_hat))

    return weights, bias, loss_history


def predict_proba(X_data, weights, bias):
    return sigmoid(X_data @ weights + bias)


def predict(X_data, weights, bias, threshold=0.5):
    return (predict_proba(X_data, weights, bias) >= threshold).astype(int)


# Train model using gradient descent
w_learned, b_learned, losses = fit_logistic_regression_gd(
    X_scaled, y, lr=0.1, epochs=1000
)

# Evaluate on training data
y_pred = predict(X_scaled, w_learned, b_learned)
accuracy = np.mean(y_pred == y)

print(f"Learned weights: {w_learned}")
print(f"Learned bias: {b_learned:.4f}")
print(f"Initial loss: {losses[0]:.4f} -> Final loss: {losses[-1]:.4f}")
print(f"Training Accuracy: {accuracy * 100:.2f}%")

```

## Output:
<img width="495" height="217" alt="image" src="https://github.com/user-attachments/assets/ef7e01db-bf3a-4a36-b000-72c6edaea63e" />


```

## Result:

Thus the program to implement Logistic Regression Using Gradient Descent is written and verified using Python programming.
