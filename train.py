"""
train.py
--------
End-to-end pipeline for the Bangalore House Price Prediction project.

Steps:
1. Load & clean raw data
2. Exploratory data analysis (saved as PNGs in /outputs)
3. Feature engineering
4. Train multiple models and compare
5. Evaluate best model, save it with joblib

Run: python train.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)

# ---------------------------------------------------------------------------
# 1. LOAD & CLEAN
# ---------------------------------------------------------------------------
df = pd.read_csv("data/bangalore_house_data.csv")
print(f"Raw shape: {df.shape}")

df = df.drop_duplicates()

# Fill missing bathroom counts with the median for that BHK size
df["bath"] = df.groupby("bhk")["bath"].transform(lambda x: x.fillna(x.median()))

# Remove obvious outliers: absurd price-per-sqft values
df["price_per_sqft"] = (df["price_lakhs"] * 100000) / df["total_sqft"]
q_low = df["price_per_sqft"].quantile(0.01)
q_high = df["price_per_sqft"].quantile(0.99)
df = df[(df["price_per_sqft"] >= q_low) & (df["price_per_sqft"] <= q_high)]

# Remove properties where sqft-per-bedroom is unrealistically small (data errors)
df = df[df["total_sqft"] / df["bhk"] >= 250]

print(f"Cleaned shape: {df.shape}")

# ---------------------------------------------------------------------------
# 2. EDA
# ---------------------------------------------------------------------------
plt.figure(figsize=(8, 5))
sns.histplot(df["price_lakhs"], bins=40, kde=True)
plt.title("Distribution of House Prices (Lakhs)")
plt.xlabel("Price (Lakhs INR)")
plt.tight_layout()
plt.savefig("outputs/price_distribution.png")
plt.close()

plt.figure(figsize=(10, 6))
top_locations = df["location"].value_counts().head(10).index
sns.boxplot(data=df[df["location"].isin(top_locations)], x="location", y="price_lakhs")
plt.xticks(rotation=45, ha="right")
plt.title("Price Spread by Location (Top 10 by listing count)")
plt.tight_layout()
plt.savefig("outputs/price_by_location.png")
plt.close()

plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x="total_sqft", y="price_lakhs", hue="bhk", palette="viridis", alpha=0.6)
plt.title("Price vs Total Sqft, colored by BHK")
plt.tight_layout()
plt.savefig("outputs/price_vs_sqft.png")
plt.close()

print("EDA plots saved to outputs/")

# ---------------------------------------------------------------------------
# 3. FEATURE ENGINEERING
# ---------------------------------------------------------------------------
# Group rare locations into "other" to avoid an overly sparse one-hot encoding
location_counts = df["location"].value_counts()
rare_locations = location_counts[location_counts < 20].index
df["location"] = df["location"].apply(lambda x: "other" if x in rare_locations else x)

features = ["location", "area_type", "bhk", "bath", "balcony", "total_sqft", "age_years"]
target = "price_lakhs"

X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

categorical_cols = ["location", "area_type"]
numeric_cols = ["bhk", "bath", "balcony", "total_sqft", "age_years"]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ],
    remainder="passthrough"
)

# ---------------------------------------------------------------------------
# 4. TRAIN & COMPARE MODELS
# ---------------------------------------------------------------------------
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Lasso Regression": Lasso(alpha=0.1),
    "Decision Tree": DecisionTreeRegressor(max_depth=8, random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42),
}

results = []
fitted_pipelines = {}

for name, model in models.items():
    pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    results.append({"Model": name, "MAE (Lakhs)": round(mae, 2),
                     "RMSE (Lakhs)": round(rmse, 2), "R2 Score": round(r2, 3)})
    fitted_pipelines[name] = pipe

results_df = pd.DataFrame(results).sort_values("R2 Score", ascending=False)
print("\nModel comparison:")
print(results_df.to_string(index=False))
results_df.to_csv("outputs/model_comparison.csv", index=False)

# ---------------------------------------------------------------------------
# 5. TUNE & SAVE BEST MODEL (Random Forest)
# ---------------------------------------------------------------------------
best_pipe = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(random_state=42))
])

param_grid = {
    "model__n_estimators": [100, 200],
    "model__max_depth": [8, 12, None],
    "model__min_samples_split": [2, 5],
}

grid = GridSearchCV(best_pipe, param_grid, cv=5, scoring="r2", n_jobs=-1)
grid.fit(X_train, y_train)

print(f"\nBest params: {grid.best_params_}")
final_preds = grid.predict(X_test)
print(f"Final tuned R2: {r2_score(y_test, final_preds):.3f}")
print(f"Final tuned MAE: {mean_absolute_error(y_test, final_preds):.2f} lakhs")

joblib.dump(grid.best_estimator_, "models/house_price_model.joblib")
print("\nSaved trained model to models/house_price_model.joblib")
