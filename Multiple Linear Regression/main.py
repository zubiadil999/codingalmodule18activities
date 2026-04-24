import pandas as pd
from sklearn import linear_model

# 1. Dataset Taiyar Karna
# Features: Area (sq ft), Bedrooms, Age (years)
# Target: Price
data = {
    "Area": [2600, 3000, 3200, 3600, 4000],
    "Bedrooms": [3, 4, np.nan, 3, 5],
    "Age": [20, 15, 18, 30, 8],
    "Price": [550000, 565000, 610000, 595000, 760000],
}

df = pd.DataFrame(data)

# 2. Data Cleaning (Missing Value Handle Karna)
# Teesre row mein bedrooms missing hain, toh median fill karenge
df.Bedrooms = df.Bedrooms.fillna(df.Bedrooms.median())

print("--- Preprocessed Data ---")
print(df)

# 3. Model Build Karna
reg = linear_model.LinearRegression()

# Model ko train karna (X = Multiple Features, y = Price)
reg.fit(df[["Area", "Bedrooms", "Age"]], df.Price)

# 4. Coefficients aur Intercept dekhna
print(f"\nCoefficients (Weights): {reg.coef_}")
print(f"Intercept: {reg.intercept_}")

# 5. Prediction Karna
# Example: Area=3000, Bedrooms=3, Age=40
prediction = reg.predict([[3000, 3, 40]])
print(f"\nPredicted Price for given features: ${prediction[0]:.2f}")
