# 🏡 Lahore House Price Prediction System (AI Prop-Tech)

An end-to-end Machine Learning solution and interactive **Streamlit** dashboard designed to provide high-precision real estate valuations in Lahore, Pakistan. Built using **XGBoost Regression**, this project simulates a professional PropTech (Property Technology) environment.

---

## 🚀 Key Features

* **🧠 AI-Powered Valuation**: Predicts market prices based on complex non-linear relationships.
* **📍 Location Intelligence**: Region-aware pricing using Label Encoding for various Lahore societies and areas.
* **📏 Hybrid Area Units**: Integrated support for local units (**Marla & Kanal**) with automatic conversion.
* **🏗️ Structural Features**: Factors in Bedrooms, Bathrooms, and the specific Built Year.
* **✨ Premium Amenities Impact**: Analyzes the price premium for features like Gyms, Pools, and Furnished status.
* **⚡ Real-Time Engine**: Instantaneous prediction feedback through a modern UI.

---

## 📊 Dataset Overview

The model is trained on a robust dataset of **18,250+ property listings** in Lahore.

* **File**: `lahore_houses.csv`
* **Target Variable**: Price (Converted from Lakh/Crore strings to PKR).
* **Key Features**:
    * **Spatial**: Location (Society/Phase), Area Size.
    * **Structural**: Bedrooms, Bathrooms, Year Built.
    * **Amenities**: Boolean mapping for Gym, Pool, Furnished, etc.

---

## 🧠 Machine Learning Architecture

### **The Algorithm: XGBoost Regressor**
We utilized the **Extreme Gradient Boosting (XGBoost)** algorithm for its superior ability to handle tabular data and its efficiency in capturing location-based pricing anomalies.

### **🔧 Preprocessing Pipeline**
1.  **Price Normalization**: Complex regex logic to convert human-readable strings (e.g., "2.5 Crore") into numeric PKR.
2.  **Area Standardization**: Standardized all land measurements into a uniform square-footage scale.
3.  **Label Encoding**: Transformed categorical location data into a format digestible by the boosting tree.
4.  **Feature Mapping**: Converted "Yes/No" amenities into Boolean (0/1) features.
5.  **Data Cleaning**: Handled missing values and removed outliers using the Interquartile Range (IQR) method.

### **📈 Performance Metrics**
* **Train/Test Split**: 80/20
* **Evaluation**: Measured via **R² Score** (Accuracy) and **Mean Absolute Error (MAE)** to ensure the model reflects true market volatility.

---

## 🖥️ Web App Interface (Streamlit)

The dashboard provides a professional "Property Appraisal" experience:

* **Inputs**: Users can select the specific Society, toggle amenities, and define land size in Marla or Kanal.
* **Outputs**: 
    * Estimated Market Value in PKR.
    * Valuation in **Crore** for local context.
    * **Market Tier Classification**: Automatically labels property as *Luxury* or *Standard* based on predicted price density.

---

## 🛠️ Tech Stack

* **Languages**: Python 🐍
* **Data Science**: Pandas, NumPy
* **Machine Learning**: Scikit-learn, **XGBoost**
* **Web Framework**: Streamlit
* **Serialization**: Pickle

---

## 🚀 Quick Start

1. **Clone the repo:**
   ```bash
   git clone [https://github.com/yourusername/lahore-proptech-ai.git](https://github.com/yourusername/lahore-proptech-ai.git)
