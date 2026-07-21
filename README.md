# 🏠 Bangalore House Price Prediction

A machine learning regression project that predicts residential property prices
in Bangalore based on location, size, number of bedrooms/bathrooms, and property age.

## 📌 Problem Statement
Real estate pricing in Bangalore varies drastically by locality, making it hard for
buyers and sellers to gauge fair value. This project builds a regression model that
estimates a property's price (in Lakhs INR) from listing attributes, and compares
multiple algorithms to find the best-performing one.

## 🧠 Tech Stack
- **Language:** Python 3
- **Libraries:** pandas, NumPy, scikit-learn, matplotlib, seaborn, joblib
- **Models compared:** Linear Regression, Ridge, Lasso, Decision Tree, Random Forest
- **Techniques:** One-hot encoding, outlier removal (IQR-based), GridSearchCV
  hyperparameter tuning, 5-fold cross-validation

## 📂 Project Structure
```
house-price-prediction/
├── data/
│   ├── generate_data.py        # generates the dataset used
│   └── bangalore_house_data.csv
├── outputs/                    # EDA plots + model comparison results
├── models/
│   └── house_price_model.joblib
├── train.py                    # full pipeline: clean → EDA → train → tune → save
├── predict.py                  # load model & predict on new input
└── README.md
```

## ⚙️ How It Works
1. **Data Cleaning** — removes duplicates, imputes missing bathroom counts by BHK
   median, strips out price-per-sqft outliers using IQR bounds, and drops listings
   with unrealistic sqft-per-bedroom ratios.
2. **EDA** — visualizes price distribution, price spread across top localities, and
   price vs. area trends (see `outputs/`).
3. **Feature Engineering** — groups rare localities into an "other" bucket to avoid
   sparse one-hot columns; encodes categorical fields via `OneHotEncoder`.
4. **Model Training** — trains 5 regression models inside an sklearn `Pipeline`,
   compares them on MAE, RMSE, and R².
5. **Tuning** — runs `GridSearchCV` on the Random Forest to tune depth, estimator
   count, and split criteria.
6. **Persistence** — saves the final trained pipeline with `joblib` for reuse.

## 📊 Results

| Model              | MAE (Lakhs) | RMSE (Lakhs) | R² Score |
|--------------------|-------------|--------------|----------|
| Linear Regression  | 4.74        | 6.24         | 0.924    |
| Ridge Regression    | 4.75        | 6.25         | 0.924    |
| Lasso Regression    | 4.88        | 6.43         | 0.919    |
| Random Forest       | 5.02        | 6.77         | 0.911    |
| Decision Tree       | 7.15        | 9.59         | 0.820    |

**Final tuned model R²: 0.92** — explains ~92% of the price variance on unseen data.

## ▶️ How to Run
```bash
git clone https://github.com/<your-username>/house-price-prediction.git
cd house-price-prediction
pip install -r requirements.txt

# (Optional) regenerate the dataset
python data/generate_data.py

# Train the model
python train.py

# Predict on a sample listing
python predict.py
```

## 📈 Sample Output
```
Predicted price: ₹67.22 Lakhs
```
for a 3 BHK, 1450 sqft, super built-up flat in HSR Layout, 4 years old.

## 🔮 Future Improvements
- Swap in a real scraped dataset (e.g. Kaggle's Bengaluru housing dataset) in place
  of the synthetic generator
- Deploy as a live web app with Streamlit/Flask for interactive predictions
- Add geolocation-based distance-to-metro/tech-park as a feature

## 👤 Author
Vikram M.H — B.E. Computer Science (AI & ML), AMC Engineering College
