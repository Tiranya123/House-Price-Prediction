
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# Load trained model
model = joblib.load("house_price_model.pkl")

# Title
st.title("🏠 House Price Prediction System")
st.write("Predict house prices using Machine Learning and Linear Regression.")

st.divider()

# User inputs
st.subheader("Enter Property Details")

col1, col2 = st.columns(2)

with col1:
    area = st.number_input("House Area (sq ft)", min_value=100, max_value=10000, value=1500)
    bedrooms = st.number_input("Number of Bedrooms", min_value=1, max_value=10, value=3)
    bathrooms = st.number_input("Number of Bathrooms", min_value=1, max_value=10, value=2)

with col2:
    location_score = st.slider("Location Score", 1, 10, 5)
    age = st.number_input("House Age (years)", min_value=0, max_value=100, value=5)

# Prediction
if st.button("Predict House Price"):
    input_data = pd.DataFrame([{
        "Area": area,
        "Bedrooms": bedrooms,
        "Bathrooms": bathrooms,
        "Location_Score": location_score,
        "Age": age
    }])

    prediction = model.predict(input_data)[0]

    st.success("House Price Prediction Completed!")

    st.metric(
        label="Estimated House Price",
        value=f"{prediction:,.2f}"
    )
