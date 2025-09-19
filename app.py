import streamlit as st
import pandas as pd
import pickle

# --- Load the saved model and scaler ---
try:
    
    with open('notebook/artifacts/model.pkl', 'rb') as model_file:
        model = pickle.load(model_file)
    with open('notebook/artifacts/scaler.pkl', 'rb') as scaler_file:
        scaler = pickle.load(scaler_file)
except FileNotFoundError:
    st.error("Model or scaler not found. Please ensure 'model.pkl' and 'scaler.pkl' are in the 'notebook/artifacts/' directory.")
    st.stop()

# --- Create the Streamlit UI ---

# Set page title
st.set_page_config(page_title="Loan Default Predictor", layout="centered")
st.title("Loan Default Risk Predictor 🏦")

st.markdown("""
Enter the applicant's details below to predict the risk of a loan default.
The model will classify the risk as **Low** (not likely to default) or **High** (likely to default).
""")

# --- Input fields for user ---
retirement_age = st.slider("Retirement Age", min_value=25, max_value=85, value=60, step=1)
debt_amount = st.number_input("Debt Amount ($)", min_value=0.0, value=5000.0, step=100.0)
monthly_savings = st.number_input("Monthly Savings ($)", min_value=0.0, value=2000.0, step=50.0)

# --- Prediction button ---
if st.button("Predict Default Risk", type="primary"):
    # Create a dataframe from the user inputs
    input_data = pd.DataFrame({
        'Retirement_Age': [retirement_age],
        'Debt_Amount': [debt_amount],
        'Monthly_Savings': [monthly_savings]
    })

    # Scale the input data using the loaded scaler
    scaled_input = scaler.transform(input_data)

    # Make prediction using the loaded model
    prediction = model.predict(scaled_input)
    prediction_proba = model.predict_proba(scaled_input)

    st.markdown("---")
    st.subheader("Prediction Result")

    # Display the result
    if prediction[0] == 0:
        st.success("✅ **Risk: Low** (Applicant is not likely to default)")
    else:
        st.error("❌ **Risk: High** (Applicant is likely to default)")

    # Display prediction probability
    st.write("Confidence Score:")
    prob_df = pd.DataFrame({
        'Not Likely to Default': [f"{prediction_proba[0][0]*100:.2f}%"],
        'Likely to Default': [f"{prediction_proba[0][1]*100:.2f}%"]
    })