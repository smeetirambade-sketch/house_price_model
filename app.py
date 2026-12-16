import streamlit as st
import joblib
import numpy as np

st.title("🏠 House Price Predictor")

size = st.number_input("Size (sqft)", min_value=500, max_value=5000, value=1500)
bedrooms = st.number_input("Bedrooms", min_value=1, max_value=6, value=3)
bathrooms = st.number_input("Bathrooms", min_value=1, max_value=5, value=2)
age = st.number_input("Age of House (years)", min_value=0, max_value=100, value=10)
location = st.slider("Location Score (1-10)", min_value=1, max_value=10, value=7)

if st.button("Predict Price"):
    model = joblib.load('house_price_model.pkl')
    features = np.array([[size, bedrooms, bathrooms, age, location]])
    price = model.predict(features)[0]
    st.success(f"Estimated Price: ${price:,.2f}")
