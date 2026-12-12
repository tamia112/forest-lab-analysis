# 🔥 Forest Fires Prevention & Risk Predictor

## 📌 Project Overview
Wildfires are highly unpredictable and are influenced by a combination of environmental conditions, weather patterns, and geographic factors. As a junior data scientist at a forestry management company, this project aims to analyze past fire occurrences, identify the key drivers of fire severity, and build predictive models to determine areas at high risk. 

This repository contains the complete data science workflow—from Exploratory Data Analysis (EDA) and Regression Modeling to a deployed interactive web application for live risk prediction.

## 🔗 Live Web Application
👉 **[Click here to try the live Forest Fire Risk Predictor]([Insert your Streamlit App URL here])**

## 📊 Dataset
The project uses the **[Forest Fires Dataset](https://archive.ics.uci.edu/dataset/162/forest+fires)** from the UCI Machine Learning Repository.
*   **Instances:** 517
*   **Features:** 12 (Meteorological and spatial data)
*   **Target:** `area` (Burned area of the forest in hectares)
*   **Key Challenge:** The target variable is heavily right-skewed (48% of fires burned 0 hectares), making it a difficult regression task.

## 🛠️ Technologies Used
*   **Data Manipulation:** Python, Pandas, NumPy
*   **Machine Learning & Stats:** Scikit-Learn, Statsmodels
*   **Data Visualization:** Matplotlib, Seaborn
*   **Web Deployment:** Streamlit

## 🧠 Data Science Workflow

### 1. Exploratory Data Analysis (EDA)
*   **Target Transformation:** Applied `log1p(area)` to normalize the heavily skewed target variable.
*   **Feature Analysis:** Discovered that weather conditions alone are noisy predictors. Rain was near-constant (98.5% zeros), so it was binarized.
*   **Multicollinearity:** Ran a Variance Inflation Factor (VIF) test. Dropped the `DC` (Drought Code) feature due to high collinearity with seasonal months.

### 2. Regression Modeling & Diagnostics
*   Built a **Baseline OLS** and a **Quadratic OLS** model (adding a `temp_squared` term to capture extreme heat effects).
*   **Diagnostics:** Analyzed Residuals vs. Fitted plots and Q-Q plots, revealing heteroscedasticity and heavy tails (the model struggles with massive outlier fires).
*   **Regularization:** Applied **Ridge** and **Lasso** regression. Lasso successfully penalized weak features (like specific days of the week) and validated the quadratic temperature term.

### 3. Classification Modeling
*   Converted the problem to binary classification (`high_risk`: 1 if a fire spreads, 0 if it burns 0 hectares).
*   Trained a **Logistic Regression** model, achieving an honest **52% accuracy** on unseen data, demonstrating the inherent difficulty of predicting wildfire behavior using only weather data.

## 💡 Key Business Insights
1.  **Seasonality:** August and September are peak fire months, but anomalous spikes occur in May and December. Resources should be deployed aggressively during these times.
2.  **Spatial Hotspots:** Fires cluster in specific X/Y grid zones, indicating a need for prioritized aerial and ground monitoring.
3.  **Model Selection:** Standard OLS is insufficient. Lasso Regression is recommended to filter out noise and focus on critical weather variables (Temperature, DMC, FFMC, Humidity).
4.  **Threshold Tuning:** For early warning systems, the logistic model's threshold should be lowered to prioritize Recall (catching all fires), accepting a higher rate of false alarms, as a missed fire is far more costly.

## 📂 Repository Structure
```text
├── forest_fire_analysis.ipynb   # Jupyter Notebook containing EDA, modeling, and diagnostics
├── app.py                       # Streamlit web application for live predictions
├── requirements.txt             # Python dependencies required to run the app
└── README.md                    # Project documentation
