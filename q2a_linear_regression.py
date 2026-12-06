import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def main():
    url = "https://raw.githubusercontent.com/selva86/datasets/master/BostonHousing.csv"
    df = pd.read_csv(url)
    df = df.apply(pd.to_numeric, errors="coerce")
    df = df.dropna()

    print("Boston Housing Dataset")
    print(f"Shape after preprocessing: {df.shape}")
    print(f"Missing values:\n{df.isnull().sum().to_dict()}")

    correlations = df.corr(numeric_only=True)["medv"].drop("medv").sort_values(key=abs, ascending=False)
    print("\nFeature correlations with medv:")
    print(correlations.round(4))

    selected_features = list(correlations.index)
    x = df[selected_features]
    y = df["medv"]

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    model = LinearRegression()
    model.fit(x_train_scaled, y_train)

    y_pred = model.predict(x_test_scaled)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print("\nLinear Regression Evaluation Metrics:")
    print(f"MAE  : {mae:.4f}")
    print(f"MSE  : {mse:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R2   : {r2:.4f}")

    comparison = pd.DataFrame({
        "Actual": y_test.values[:10],
        "Predicted": np.round(y_pred[:10], 2)
    })
    print("\nSample Predictions:")
    print(comparison.to_string(index=False))

    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, color="teal", alpha=0.7, edgecolors="k")
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Ideal Fit")
    plt.xlabel("Actual Housing Prices (MEDV)")
    plt.ylabel("Predicted Housing Prices (MEDV)")
    plt.title(f"Linear Regression: Actual vs Predicted (R2 = {r2:.3f})")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
