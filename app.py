import streamlit as st
import pandas as pd
import numpy as np
from ucimlrepo import fetch_ucirepo
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# --- 1. PAGE SETUP & CUSTOM CSS ---
st.set_page_config(page_title="Forest Fire Predictor", page_icon="🔥", layout="centered")

# Add custom CSS for a fade-in animation effect
st.markdown("""
<style>
    @keyframes fadein {
        from { opacity: 0; transform: translateY(20px); }
        to { opacity: 1; transform: translateY(0); }
    }
    .fade-in {
        animation: fadein 1s ease-in-out;
    }
</style>
""", unsafe_allow_html=True)

st.title("🔥 Forest Fire Risk Predictor")
st.markdown("Enter the weather conditions below to predict the likelihood of a forest fire spreading.")

# --- 2. TRAIN MODEL IN THE BACKGROUND ---
@st.cache_resource
def load_and_train_model():
    forest_fires = fetch_ucirepo(id=162)
    X = forest_fires.data.features
    y = forest_fires.data.targets
    df = pd.concat([X, y], axis=1)
    
    df["high_risk"] = (df["area"] > 0).astype(int)
    df_encoded = pd.get_dummies(df, columns=["month", "day"], drop_first=True)
    
    X_final = df_encoded.drop(columns=["area", "high_risk"])
    y_final = df_encoded["high_risk"]
    feature_columns = X_final.columns.tolist()
    
    X_train, X_test, y_train, y_test = train_test_split(X_final, y_final, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_scaled, y_train)
    
    return model, scaler, feature_columns

with st.spinner("Preparing AI model and historical data..."):
    model, scaler, feature_columns = load_and_train_model()

# --- 3. USER INPUT FORM (NUMBER INPUTS) ---
st.subheader("Weather Conditions")

# We use st.columns to make the form look neat
col1, col2, col3 = st.columns(3)

with col1:
    month = st.selectbox("Month", ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], index=7)
    temp = st.number_input("Temperature (°C)", min_value=0.0, max_value=50.0, value=25.0, step=1.0)
    
with col2:
    rh = st.number_input("Relative Humidity (%)", min_value=0, max_value=100, value=40, step=1)
    wind = st.number_input("Wind Speed (km/h)", min_value=0.0, max_value=20.0, value=4.0, step=0.5)
    
with col3:
    rain = st.number_input("Rain (mm/m2)", min_value=0.0, max_value=10.0, value=0.0, step=0.1)
    dmc = st.number_input("DMC Index (Duff Moisture)", min_value=0.0, max_value=300.0, value=100.0, step=5.0)

st.markdown("---")

# --- 4. PREDICTION & TRANSITIONS ---
if st.button("Predict Fire Risk", type="primary", use_container_width=True):
    
    # Prepare input
    user_input = {
        "X": 7, "Y": 5, "FFMC": 85.0, "DMC": dmc, "DC": 500.0, "ISI": 5.0,
        "temp": temp, "RH": rh, "wind": wind, "rain": rain,
        "rain_binary": 1 if rain > 0 else 0
    }
    
    input_df = pd.DataFrame(0, index=[0], columns=feature_columns)
    for key, value in user_input.items():
        if key in input_df.columns:
            input_df[key] = value
    if f"month_{month}" in input_df.columns:
        input_df[f"month_{month}"] = 1

    # Scale and Predict
    input_scaled = scaler.transform(input_df)
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]
    
    st.subheader("Prediction Results")
    
    # HIGH RISK RESULT
    if prediction == 1:
        st.markdown('<div class="fade-in">', unsafe_allow_html=True)
        st.error(f"🚨 **HIGH RISK**: Conditions are highly favorable for a spreading fire. (Probability: {probability:.1%})")
        st.warning("**Recommendation:** Alert local firefighting units, issue public warnings, and increase aerial monitoring in high-risk zones.")
        st.markdown('</div>', unsafe_allow_html=True)
        
    # LOW RISK RESULT
    else:
        st.markdown('<div class="fade-in">', unsafe_allow_html=True)
        st.success(f"✅ **LOW RISK**: Fire is unlikely to spread significantly. (Probability: {1-probability:.1%})")
        st.info("**Recommendation:** Maintain normal monitoring operations. Weather conditions are relatively safe.")
        st.markdown('</div>', unsafe_allow_html=True)
        
        # Add a fun transition effect for low risk!
        st.balloons()