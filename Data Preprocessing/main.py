import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder

# 1. Dummy Dataset Create Karna
data = {
    "Age": [25, 30, np.nan, 35, 40],
    "Salary": [50000, np.nan, 60000, 70000, 80000],
    "Purchased": ["Yes", "No", "Yes", "No", "Yes"],
}

df = pd.DataFrame(data)
print("--- Original Data ---")
print(df)

# 2. Handling Missing Values (Imputation)
# Hum Mean (average) se missing values fill karenge
imputer = SimpleImputer(strategy="mean")
df[["Age", "Salary"]] = imputer.fit_transform(df[["Age", "Salary"]])

# 3. Encoding Categorical Data
# 'Yes'/'No' ko 1 aur 0 mein convert karna
le = LabelEncoder()
df["Purchased"] = le.fit_transform(df["Purchased"])

print("\n--- After Handling Missing Values & Encoding ---")
print(df)

# 4. Feature Scaling
# Data ko ek standard range mein lana takki ML model confuse na ho
scaler = StandardScaler()
df_scaled = scaler.fit_transform(df)

print("\n--- After Feature Scaling (Final Preprocessed Data) ---")
print(df_scaled)
