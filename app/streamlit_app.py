
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os

st.set_page_config(page_title="Zomato Success Predictor", layout="centered")
st.title("Zomato Restaurant Success Predictor")
st.write("Enter the restaurant details below to check if it will be successful!")

# --- LOAD SAVED FILES ---

base_path = r'C:\project_structure\project_structure'
model_path = os.path.join(base_path, 'models', 'zomato_model.pkl')
scaler_path = os.path.join(base_path, 'models', 'zomato_scaler.pkl')
options_path = os.path.join(base_path, 'zomato_options.json')


@st.cache_resource
def load_artifacts():
    try:
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        with open(options_path, 'r') as f:
            options = json.load(f)
        return model, scaler, options
    except FileNotFoundError as e:
        st.error(f"Error loading files: {e}")
        return None, None, None

model, scaler, options = load_artifacts()

if model is not None:
    # --- CREATE INPUT FORM ---
    with st.form("prediction_form"):
        st.subheader("Restaurant Details")
        
        col1, col2 = st.columns(2)
        
        with col1:
            online_order = st.selectbox("Online Ordering", options['online_order'].keys())
            book_table = st.selectbox("Table Booking", options['book_table'].keys())
            location = st.selectbox("Location", options['location'].keys())
            rest_type = st.selectbox("Restaurant Type", options['rest_type'].keys())
            
        with col2:
            cuisines = st.selectbox("Cuisines", options['cuisines'].keys())
            type_val = st.selectbox("Type (Buffet/Dining)", options['type'].keys())
            votes = st.number_input("Number of Votes", min_value=0, value=100)
            cost = st.number_input("Cost for Two (Rupees)", min_value=0.0, value=500.0)

        submit = st.form_submit_button(" Predict Success")

    #  PREDICTION LOGIC ---
    if submit:
        
        input_data = {
            'online_order': options['online_order'][online_order],
            'book_table': options['book_table'][book_table],
            'votes': votes,
            'location': options['location'][location],
            'rest_type': options['rest_type'][rest_type],
            'cuisines': options['cuisines'][cuisines],
            'type': options['type'][type_val],
            'cost': cost
        }
        
        # B. Convert to Array (MUST BE IN THE EXACT SAME ORDER AS TRAINING)
        # The order was: online_order, book_table, votes, location, rest_type, cuisines, type, cost
        input_array = np.array([
            input_data['online_order'],
            input_data['book_table'],
            input_data['votes'],
            input_data['location'],
            input_data['rest_type'],
            input_data['cuisines'],
            input_data['type'],
            input_data['cost']
        ]).reshape(1, -1)
        
        # C. Scale Data (Using the loaded scaler)
        scaled_input = scaler.transform(input_array)
        
        # D. Predict
        prediction = model.predict(scaled_input)[0]
        probability = model.predict_proba(scaled_input)[0][1] # Probability of Success
        
        # E. Show Result
        st.divider()
        if prediction == 1:
            st.success(f"✅ SUCCESS! This restaurant is likely to be recommended.")
            st.metric("Success Probability", f"{probability * 100:.2f}%")
        else:
            st.error(f"❌ FAILURE. This restaurant is likely to struggle.")
            st.metric("Success Probability", f"{probability * 100:.2f}%")