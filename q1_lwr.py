import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error


def gaussian_weights(x_query, x_train, tau):
    diff = x_train[:, 1] - x_query
    weights = np.exp(-(diff ** 2) / (2 * (tau ** 2)))
    return np.diag(weights)


def locally_weighted_regression(x_query_points, x_train, y_train, tau):
    predictions = []
    n_features = x_train.shape[1]
    reg = 1e-6 * np.eye(n_features)
    for x0 in x_query_points:
        w = gaussian_weights(x0, x_train, tau)
        xtw = x_train.T @ w
        theta = np.linalg.pinv(xtw @ x_train + reg) @ xtw @ y_train
        pred = np.array([1.0, x0]) @ theta
        predictions.append(pred)
    return np.array(predictions)


def main():
    diabetes = load_diabetes(as_frame=True)
    df = diabetes.frame.copy()
    df = df.dropna()

    feature_raw = df[["bmi"]].values
    target = df["target"].values

    scaler = MinMaxScaler()
    feature_scaled = scaler.fit_transform(feature_raw).ravel()

    sort_idx = np.argsort(feature_scaled)
    x_sorted = feature_scaled[sort_idx]
    y_sorted = target[sort_idx]

    x_design = np.column_stack((np.ones(len(x_sorted)), x_sorted))

    tau_values = [0.03, 0.1, 0.3, 0.8]
    sample_inputs = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
    x_grid = np.linspace(x_sorted.min(), x_sorted.max(), 150)

    print("Locally Weighted Regression (Diabetes BMI vs Target)")
    print(f"Dataset shape: {df.shape}")
    print("\nPredictions at selected normalized BMI points:")

    mse_results = {}
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.ravel()

    for idx, tau in enumerate(tau_values):
        y_pred_train = locally_weighted_regression(x_sorted, x_design, y_sorted, tau)
        y_pred_grid = locally_weighted_regression(x_grid, x_design, y_sorted, tau)
        y_pred_samples = locally_weighted_regression(sample_inputs, x_design, y_sorted, tau)

        mse = mean_squared_error(y_sorted, y_pred_train)
        mse_results[tau] = mse

        sample_str = ", ".join(f"{x:.1f} -> {p:.2f}" for x, p in zip(sample_inputs, y_pred_samples))
        print(f"tau = {tau:<4} | MSE = {mse:8.2f} | Samples: {sample_str}")

        axes[idx].scatter(x_sorted, y_sorted, color="steelblue", alpha=0.45, s=18, label="Original Data")
        axes[idx].plot(x_grid, y_pred_grid, color="crimson", linewidth=2.2, label=f"LWR (tau={tau})")
        axes[idx].scatter(sample_inputs, y_pred_samples, color="black", zorder=5, s=35, label="Test Points")
        axes[idx].set_title(f"tau = {tau} (Train MSE = {mse:.2f})")
        axes[idx].set_xlabel("Normalized BMI")
        axes[idx].set_ylabel("Disease Progression")
        axes[idx].legend()
        axes[idx].grid(True, linestyle="--", alpha=0.4)

    print("\nBandwidth (tau) Analysis:")
    print("- Very small tau (e.g., 0.03) gives high weight only to immediate neighbors, producing a wiggly curve with lower training error (risk of overfitting).")
    print("- Moderate tau (e.g., 0.1 - 0.3) captures smooth local trends while balancing bias and variance.")
    print("- Large tau (e.g., 0.8) assigns broad weights across the dataset, smoothing the curve toward global linear regression (higher bias).")

    plt.suptitle("Locally Weighted Regression with Different Bandwidths (tau)", fontsize=14)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
