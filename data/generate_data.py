"""
generate_data.py
-----------------
Generates a realistic synthetic dataset of Bangalore housing listings.

NOTE: In a real-world version of this project, replace this synthetic
generator with a real dataset (e.g. the "Bengaluru House Price Data"
dataset from Kaggle: https://www.kaggle.com/datasets/amitabhajoy/bengaluru-house-price-data).
This script exists so you can run the full pipeline end-to-end immediately,
then swap in real data later without changing any downstream code —
just keep the same column names.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

N = 4000

locations = [
    "Whitefield", "Electronic City", "Marathahalli", "HSR Layout",
    "Koramangala", "Indiranagar", "Jayanagar", "JP Nagar",
    "Yelahanka", "Hebbal", "Bellandur", "Sarjapur Road",
    "Rajajinagar", "Malleshwaram", "BTM Layout", "Kanakapura Road"
]

# Rough relative desirability multiplier per location (affects price/sqft)
location_multiplier = {
    "Whitefield": 1.05, "Electronic City": 0.85, "Marathahalli": 1.0,
    "HSR Layout": 1.2, "Koramangala": 1.4, "Indiranagar": 1.45,
    "Jayanagar": 1.15, "JP Nagar": 1.05, "Yelahanka": 0.8,
    "Hebbal": 1.1, "Bellandur": 1.1, "Sarjapur Road": 0.95,
    "Rajajinagar": 1.2, "Malleshwaram": 1.3, "BTM Layout": 1.0,
    "Kanakapura Road": 0.75
}

area_types = ["Super built-up Area", "Built-up Area", "Plot Area", "Carpet Area"]

rows = []
for _ in range(N):
    location = np.random.choice(locations)
    bhk = np.random.choice([1, 2, 3, 4, 5], p=[0.1, 0.35, 0.35, 0.15, 0.05])
    bath = min(bhk + np.random.choice([0, 1]), bhk + 1)
    total_sqft = np.random.normal(loc=550 + bhk * 400, scale=150)
    total_sqft = max(300, round(total_sqft))
    area_type = np.random.choice(area_types, p=[0.55, 0.2, 0.15, 0.1])
    age_years = np.random.randint(0, 25)
    balcony = np.random.choice([0, 1, 2, 3], p=[0.1, 0.4, 0.35, 0.15])

    base_price_per_sqft = 4200 * location_multiplier[location]
    age_discount = max(0.6, 1 - age_years * 0.015)
    noise = np.random.normal(1, 0.08)

    price_per_sqft = base_price_per_sqft * age_discount * noise
    price_lakhs = round((price_per_sqft * total_sqft) / 100000, 2)

    rows.append([location, area_type, bhk, bath, balcony, total_sqft, age_years, price_lakhs])

df = pd.DataFrame(rows, columns=[
    "location", "area_type", "bhk", "bath", "balcony",
    "total_sqft", "age_years", "price_lakhs"
])

# Inject a small amount of missing data + duplicates, like a real scraped dataset would have
missing_idx = np.random.choice(df.index, size=int(0.03 * N), replace=False)
df.loc[missing_idx, "bath"] = np.nan

dupe_rows = df.sample(20, random_state=1)
df = pd.concat([df, dupe_rows], ignore_index=True)

df.to_csv("/home/claude/house-price-prediction/data/bangalore_house_data.csv", index=False)
print(f"Saved {len(df)} rows to bangalore_house_data.csv")
print(df.head())
