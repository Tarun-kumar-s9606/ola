import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Load data
@st.cache_data
def load_data():
    url = "https://github.com/RimjimRazdan/cars_price_prediction/raw/master/car%20data.csv"
    df = pd.read_csv(url)
    df['Car_Age'] = 2025 - df['Year']
    df.drop(['Car_Name', 'Year'], axis=1, inplace=True)
    return df

df = load_data()

# Train model
@st.cache_resource
def train_model():
    X = df.drop('Selling_Price', axis=1)
    y = df['Selling_Price']
    cat_cols = ['Fuel_Type', 'Seller_Type', 'Transmission']

    preprocessor = ColumnTransformer([
        ('encoder', OneHotEncoder(drop='first'), cat_cols)
    ], remainder='passthrough')

    model = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
    ])

    model.fit(X, y)
    return model, X

model, X_train_data = train_model()

# UI
st.title("🚗 Used Car Price Predictor")
st.markdown("Enter the car details below:")

# Input widgets
present_price = st.number_input("Present Price (in Lakhs)", min_value=0.0, max_value=100.0, step=0.5)
kms_driven = st.number_input("Kilometers Driven", min_value=0)
owner = st.selectbox("Number of Owners", options=[0, 1, 3])
fuel_type = st.selectbox("Fuel Type", options=['Petrol', 'Diesel', 'CNG'])
seller_type = st.selectbox("Seller Type", options=['Dealer', 'Individual'])
transmission = st.selectbox("Transmission", options=['Manual', 'Automatic'])
car_age = st.slider("Car Age (Years)", min_value=0, max_value=30, step=1)

# Predict button
if st.button("Predict Price"):
    input_df = pd.DataFrame([{
        'Present_Price': present_price,
        'Kms_Driven': kms_driven,
        'Owner': owner,
        'Fuel_Type': fuel_type,
        'Seller_Type': seller_type,
        'Transmission': transmission,
        'Car_Age': car_age
    }])
    prediction = model.predict(input_df)[0]
    st.success(f"💰 Estimated Selling Price: ₹ {prediction:.2f} Lakhs")

# Display sample training data
with st.expander("🔍 View Sample Data"):
    st.dataframe(X_train_data.head())

pip install streamlit pandas scikit-learn joblib
streamlit run app.py

