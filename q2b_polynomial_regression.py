import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def main():
    df = sns.load_dataset("mpg").copy()
    print("Auto MPG Dataset")
    print(f"Initial shape: {df.shape}")
    print(f"Missing values before handling:\n{df.isnull().sum()}")

    df["horsepower"] = df["horsepower"].fillna(df["horsepower"].median())

    features = ["cylinders", "displacement", "horsepower", "weight", "acceleration", "model_year"]
    x = df[features]
    y = df["mpg"]

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

    degrees = [1, 2, 3]
    results = []
    predictions_by_degree = {}

    for degree in degrees:
        pipeline = Pipeline([
            ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression())
        ])
        pipeline.fit(x_train, y_train)
        y_pred = pipeline.predict(x_test)
        predictions_by_degree[degree] = y_pred

        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        results.append({"Degree": degree, "MAE": mae, "MSE": mse, "R2": r2})

    results_df = pd.DataFrame(results)
    print("\nMulti-Feature Polynomial Regression Comparison:")
    print(results_df.to_string(index=False))

    sample_df = pd.DataFrame({
        "Actual_MPG": y_test.values[:8],
        "Deg1_Pred": np.round(predictions_by_degree[1][:8], 2),
        "Deg2_Pred": np.round(predictions_by_degree[2][:8], 2),
        "Deg3_Pred": np.round(predictions_by_degree[3][:8], 2)
    })
    print("\nSample Predictions:")
    print(sample_df.to_string(index=False))

    x_hp = df[["horsepower"]].values
    x_hp_train, x_hp_test, y_hp_train, y_hp_test = train_test_split(x_hp, y, test_size=0.2, random_state=42)
    hp_grid = np.linspace(x_hp.min(), x_hp.max(), 200).reshape(-1, 1)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].scatter(x_hp_test, y_hp_test, color="gray", alpha=0.5, label="Actual Data")
    colors = {1: "blue", 2: "green", 3: "red"}
    for degree in degrees:
        hp_pipe = Pipeline([
            ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression())
        ])
        hp_pipe.fit(x_hp_train, y_hp_train)
        axes[0].plot(hp_grid, hp_pipe.predict(hp_grid), color=colors[degree], linewidth=2, label=f"Degree {degree}")
    axes[0].set_title("Horsepower vs MPG (Polynomial Fits)")
    axes[0].set_xlabel("Horsepower")
    axes[0].set_ylabel("MPG")
    axes[0].legend()
    axes[0].grid(True, linestyle="--", alpha=0.4)

    best_degree = int(results_df.loc[results_df["R2"].idxmax(), "Degree"])
    best_pred = predictions_by_degree[best_degree]
    axes[1].scatter(y_test, best_pred, color="darkorange", alpha=0.7, edgecolors="k")
    min_val = min(y_test.min(), best_pred.min())
    max_val = max(y_test.max(), best_pred.max())
    axes[1].plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2)
    axes[1].set_title(f"Best Model (Degree {best_degree}): Actual vs Predicted MPG")
    axes[1].set_xlabel("Actual MPG")
    axes[1].set_ylabel("Predicted MPG")
    axes[1].grid(True, linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
