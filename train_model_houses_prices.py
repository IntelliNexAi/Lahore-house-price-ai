import pandas as pd
import numpy as np
import re
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# ---------------------------------------------------------
# 1. Helper Functions
# ---------------------------------------------------------

def convert_price(price_str):
    """Converts '8.15 Crore' or '90 Lakh' to raw integer."""
    if pd.isna(price_str): return 0
    price_str = str(price_str).lower()
    try:
        val = float(re.findall(r"[-+]?\d*\.\d+|\d+", price_str)[0])
        if 'crore' in price_str:
            return int(val * 10_000_000)
        elif 'lakh' in price_str:
            return int(val * 100_000)
        return int(val)
    except:
        return 0

def convert_area(area_str):
    """Converts '1 Kanal' or '5 Marla' to Square Feet."""
    if pd.isna(area_str): return 0
    area_str = str(area_str).lower()
    try:
        val = float(re.findall(r"[-+]?\d*\.\d+|\d+", area_str)[0])
        if 'kanal' in area_str:
            return val * 4500  # 1 Kanal = 20 Marla * 225
        elif 'marla' in area_str:
            return val * 225   # Standard Lahore Marla
        return val
    except:
        return 0

# ---------------------------------------------------------
# 2. Data Loading & Robust Cleaning
# ---------------------------------------------------------

print("Loading data...")
try:
    df = pd.read_csv('lahore_houses.csv')
except FileNotFoundError:
    print("Error: 'lahore_houses.csv' not found. Please check the file path.")
    exit()

# Convert Target and Area
df['Price_Numeric'] = df['Price'].apply(convert_price)
df['Area_SqFt'] = df['Area'].apply(convert_area)

# FIX: Force Bedrooms, Bathrooms, and Year to be Numeric
# This handles the 'str' error by extracting digits and converting to float
for col in ['Bedrooms', 'Bathrooms', 'Built Year']:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col].astype(str).str.extract('(\d+)', expand=False), errors='coerce')

# Handle Missing Values
df['Built Year'] = df['Built Year'].fillna(df['Built Year'].median())
df['Bedrooms'] = df['Bedrooms'].fillna(df['Bedrooms'].mode()[0])
df['Bathrooms'] = df['Bathrooms'].fillna(df['Bathrooms'].mode()[0])

# Clean Boolean Columns
bool_cols = ['Furnished', 'Gym', 'Swimming Pool', 'Lawn/Garden', 'Electricity Backup']
for col in bool_cols:
    if col in df.columns:
        # Maps common variations to 0 and 1
        df[col] = df[col].map({True: 1, False: 0, 'True': 1, 'False': 0, 1: 1, 0: 0, 'yes': 1, 'no': 0}).fillna(0).astype(int)
    else:
        # Create column with 0s if it doesn't exist in CSV to avoid training errors
        df[col] = 0

# Process Location
df['Area_Name'] = df['Location'].apply(lambda x: x.split(',')[1].strip() if ',' in str(x) else str(x))
le = LabelEncoder()
df['Location_Encoded'] = le.fit_transform(df['Area_Name'])

# ---------------------------------------------------------
# 3. Model Training
# ---------------------------------------------------------

# Define final feature set
features = ['Area_SqFt', 'Bedrooms', 'Bathrooms', 'Location_Encoded', 
            'Built Year', 'Furnished', 'Gym', 'Swimming Pool']

X = df[features].astype(float) # Final cast to float to satisfy XGBoost
y = df['Price_Numeric']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Initialize Model
model = XGBRegressor(
    n_estimators=500, 
    learning_rate=0.05, 
    max_depth=6, 
    objective='reg:squarederror',
    random_state=42
)

print(f"Training on {len(X_train)} rows...")
model.fit(X_train, y_train)

# ---------------------------------------------------------
# 4. Evaluation
# ---------------------------------------------------------

predictions = model.predict(X_test)
r2 = r2_score(y_test, predictions)
mae = mean_absolute_error(y_test, predictions)

print("\n--- Model Performance ---")
print(f"R2 Score: {r2:.4f}")
print(f"Mean Absolute Error: PKR {mae:,.0f}")

# ---------------------------------------------------------
# 5. Save the Model and Encoder
# ---------------------------------------------------------

with open('house_model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)

print("\nSuccess! Model and LabelEncoder saved to disk.")

# ---------------------------------------------------------
# 6. Quick Test Prediction
# ---------------------------------------------------------
# Example: 5 Marla (1125 sqft), 3 Bed, 3 Bath, Location Index 0, Built 2023, No Amenities
sample_data = pd.DataFrame([[1125, 3, 3, 0, 2023, 0, 0, 0]], columns=features)
prediction = model.predict(sample_data)
print(f"\nSample Prediction (5 Marla House): PKR {prediction[0]:,.0f}")

