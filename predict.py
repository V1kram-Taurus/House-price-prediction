"""
predict.py
----------
Loads the trained model and predicts the price for a new house listing.
Run: python predict.py
"""

import pandas as pd
import joblib

model = joblib.load("models/house_price_model.joblib")

# Example new listing — edit these values to test your own inputs
new_listing = pd.DataFrame([{
    "location": "HSR Layout",
    "area_type": "Super built-up Area",
    "bhk": 3,
    "bath": 3,
    "balcony": 2,
    "total_sqft": 1450,
    "age_years": 4
}])

predicted_price = model.predict(new_listing)[0]
print(f"Predicted price: ₹{predicted_price:.2f} Lakhs")
