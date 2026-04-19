import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load the trained feature-engineered model
@st.cache_resource
def load_model():
    model = joblib.load('ford_model_fe.pkl')
    metadata = joblib.load('model_metadata_fe.pkl')
    return model, metadata

# Page configuration
st.set_page_config(
    page_title="Ford Car Price Predictor",
    page_icon="🚗",
    layout="wide"
)

# Title and description
st.title("🚗 Ford Car Price Prediction System")
st.markdown("### Predict the price of a Ford car based on its specifications")

metadata = {}

try:
    model, metadata = load_model()
    
    # Create two columns for input
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Basic Information")
        year = st.number_input("Year", min_value=2000, max_value=2025, value=2020, step=1)
        mileage = st.number_input("Mileage (miles)", min_value=0, max_value=200000, value=30000, step=1000)
        tax = st.number_input("Tax (£)", min_value=0, max_value=600, value=150, step=10)
        
    with col2:
        st.subheader("Specifications")
        mpg = st.number_input("MPG (Miles per Gallon)", min_value=0.0, max_value=100.0, value=50.0, step=0.1)
        engine_size = st.selectbox("Engine Size (L)", [1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0, 2.3, 2.5, 3.0])
        
    # Categorical inputs - same categories as training data
    st.subheader("Car Details")
    col3, col4, col5 = st.columns(3)
    
    with col3:
        model_type = st.selectbox(
            "Model",
            [' Fiesta', ' Focus', ' Puma', ' Kuga', ' EcoSport', ' C-MAX', 
             ' Mondeo', ' Ka+', ' Tourneo Custom', ' S-MAX', ' B-MAX', 
             ' Edge', ' Tourneo Connect', ' Grand C-MAX', ' KA', ' Galaxy', 
             ' Mustang', ' Grand Tourneo Connect', ' Fusion']
        )
    with col4:
        transmission = st.selectbox("Transmission", ['Automatic', 'Manual', 'Semi-Auto'])
    with col5:
        fuel_type = st.selectbox("Fuel Type", ['Petrol', 'Diesel', 'Hybrid'])
    
    # Prediction button
    if st.button("🔍 Predict Price", type="primary"):
        with st.spinner("Calculating price..."):
            # Compute engineered features exactly like in training
            current_year = 2025
            car_age = current_year - year
            mileage_per_year = mileage / (car_age + 1)

            # Create input dataframe including engineered features
            input_data_fe = pd.DataFrame({
                'model': [model_type],
                'year': [year],
                'transmission': [transmission],
                'mileage': [mileage],
                'fuelType': [fuel_type],
                'tax': [tax],
                'mpg': [mpg],
                'engineSize': [engine_size],
                'car_age': [car_age],
                'mileage_per_year': [mileage_per_year]
            })
            
            # Apply the same preprocessing used during training
            input_data_transformed = metadata['column_transformer'].transform(input_data_fe)
            
            # Make prediction
            predicted_price = model.predict(input_data_transformed)[0]
            
            # Display results
            st.success("### Prediction Complete!")
            st.metric(label="Estimated Price", value=f"£{predicted_price:,.2f}")
            
            # Additional information
            st.info(f"""
            **Car Summary:**
            - **Year:** {year}
            - **Mileage:** {mileage:,} miles
            - **Model:** {model_type.strip()}
            - **Transmission:** {transmission}
            - **Fuel Type:** {fuel_type}
            - **Engine Size:** {engine_size}L
            - **MPG:** {mpg}
            - **Tax:** £{tax}
            """)
            
            # Show confidence interval (approximate)
            lower_bound = predicted_price * 0.90
            upper_bound = predicted_price * 1.10
            
            st.warning(f"**Price Range:** £{lower_bound:,.2f} - £{upper_bound:,.2f}")
            
except FileNotFoundError:
    st.error("⚠️ Model files not found! Please ensure 'ford_model_fe.pkl' and 'model_metadata_fe.pkl' are in the same directory.")
except Exception as e:
    st.error(f"⚠️ An error occurred: {str(e)}")

# Sidebar with information
with st.sidebar:
    st.header("ℹ️ About")
    st.info("""
    This application predicts Ford car prices using a Multiple Linear Regression model
    with feature engineering (car_age, mileage_per_year).
    
    **Features considered:**
    - Year
    - Mileage
    - Tax
    - MPG
    - Engine size
    - Model type
    - Transmission
    - Fuel type
    - Car age
    - Mileage per year
    """)
    
    st.header("📊 Model Info")
    st.text("Algorithm: Linear Regression")
    st.text("Features: 10 (with feature engineering)")
    st.text("Encoding: One-Hot + numeric passthrough")
    r2_test = metadata.get('r2_test')
    if r2_test is not None:
        st.text(f"R² Score (test): {r2_test:.4f}")
    else:
        st.text("R² Score (test): N/A")
    
    st.header("📝 Instructions")
    st.markdown("""
    1. Enter car specifications
    2. Click 'Predict Price'
    3. View estimated price
    """)