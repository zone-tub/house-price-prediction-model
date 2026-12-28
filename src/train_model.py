from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "dataset" / "train.csv"
OUTPUT_DIR = ROOT_DIR / "output"
VISUALIZATION_DIR = ROOT_DIR / "visualizations"

OUTPUT_DIR.mkdir(exist_ok=True)
VISUALIZATION_DIR.mkdir(exist_ok=True)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        "Dataset not found. Download train.csv from the Kaggle House Prices "
        "competition and place it inside the dataset folder."
    )

df = pd.read_csv(DATA_PATH)

if "SalePrice" not in df.columns:
    raise ValueError("The dataset must contain a SalePrice column.")

df = df.drop_duplicates()
df = df.dropna(subset=["SalePrice"])

X = df.drop(columns=["SalePrice"])
y = df["SalePrice"]

if "Id" in X.columns:
    X = X.drop(columns=["Id"])

numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
categorical_features = X.select_dtypes(exclude=["number"]).columns.tolist()

numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ]
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ]
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model.fit(X_train, y_train)
predictions = model.predict(X_test)

r2 = r2_score(y_test, predictions)
mae = mean_absolute_error(y_test, predictions)
rmse = mean_squared_error(y_test, predictions) ** 0.5

metrics = {
    "R2 score": float(r2),
    "Mean Absolute Error": float(mae),
    "Root Mean Squared Error": float(rmse),
    "Training rows": int(len(X_train)),
    "Testing rows": int(len(X_test))
}

predictions_df = pd.DataFrame(
    {
        "Actual Price": y_test.to_numpy(),
        "Predicted Price": predictions
    },
    index=y_test.index
).sort_index()

predictions_df.to_csv(OUTPUT_DIR / "predictions.csv", index_label="Row")

with open(OUTPUT_DIR / "metrics.json", "w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=4)

plt.figure(figsize=(8, 6))
plt.scatter(y_test, predictions, alpha=0.65)
lower_limit = min(y_test.min(), predictions.min())
upper_limit = max(y_test.max(), predictions.max())
plt.plot(
    [lower_limit, upper_limit],
    [lower_limit, upper_limit],
    linestyle="--"
)
plt.title("Actual vs Predicted House Prices")
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.tight_layout()
plt.savefig(VISUALIZATION_DIR / "actual_vs_predicted.png", dpi=300)
plt.close()

print("Model training completed.")
print(f"R2 score: {r2:.4f}")
print(f"Mean Absolute Error: {mae:.2f}")
print(f"Root Mean Squared Error: {rmse:.2f}")
print(f"Predictions saved to: {OUTPUT_DIR / 'predictions.csv'}")
print(f"Metrics saved to: {OUTPUT_DIR / 'metrics.json'}")
print(
    "Actual vs predicted plot saved to: "
    f"{VISUALIZATION_DIR / 'actual_vs_predicted.png'}"
)
