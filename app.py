# Laptop Price Prediction App

import streamlit as st
import pandas as pd
import numpy as np
import pickle

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(page_title="Laptop Price Predictor", page_icon="💻", layout="centered")

# -------------------------------
# Custom CSS
# -------------------------------
st.markdown("""
<style>

/* Background */
.stApp {
    background: linear-gradient(135deg,#0f2027,#203a43,#2c5364);
    color:white;
}

/* Title */
h1 {
    text-align:center;
    font-size:40px;
    color:white;
}

/* Labels */
label {
    color:white !important;
    font-weight:bold;
}

/* Selectbox */
div[data-baseweb="select"] {
    background-color:#f0f2f6 !important;
    border-radius:8px;
}

/* Number input */
input {
    background-color:#f0f2f6 !important;
    color:black !important;
}

/* Button */
.stButton > button {
    background-color:#ff4b4b;
    color:white;
    font-size:18px;
    padding:12px 30px;
    border-radius:10px;
    border:none;
    font-weight:bold;
    width:100%;
}

/* Hover */
.stButton > button:hover {
    background-color:#ff1a1a;
}

/* Prediction Box */
.prediction-box {
    background-color:#1abc9c;
    padding:30px;
    border-radius:15px;
    text-align:center;
    font-size:30px;
    font-weight:bold;
    color:white;
    margin-top:30px;
}

</style>
""", unsafe_allow_html=True)

# -------------------------------
# Load Model Files
# -------------------------------
model = pickle.load(open("laptop_price_model.pkl","rb"))
scaler = pickle.load(open("scaler.pkl","rb"))
encoders = pickle.load(open("encoders.pkl","rb"))

data = pd.read_csv("laptop_price.csv",encoding="latin1")

# -------------------------------
# Data Preprocessing
# -------------------------------
data = data.drop("laptop_ID",axis=1)

data['Ram'] = data['Ram'].str.replace('GB','')
data['Ram'] = data['Ram'].astype(int)

data['Weight'] = data['Weight'].str.replace('kg','')
data['Weight'] = data['Weight'].astype(float)

# -------------------------------
# Title
# -------------------------------
st.title("💻 Laptop Price Prediction")

st.write("Enter laptop specifications to predict price")

# -------------------------------
# Inputs
# -------------------------------
company = st.selectbox("Company",data['Company'].unique())

product = st.selectbox("Product",data['Product'].unique())

typename = st.selectbox("Type",data['TypeName'].unique())

inches = st.selectbox("Screen Size",sorted(data['Inches'].unique()))

resolution = st.selectbox("Screen Resolution",data['ScreenResolution'].unique())

cpu = st.selectbox("CPU",data['Cpu'].unique())

ram = st.selectbox("RAM (GB)",sorted(data['Ram'].unique()))

memory = st.selectbox("Memory",data['Memory'].unique())

gpu = st.selectbox("GPU",data['Gpu'].unique())

opsys = st.selectbox("Operating System",data['OpSys'].unique())

weight = st.number_input("Weight (kg)",1.0,5.0,step=0.1)

# -------------------------------
# Prediction
# -------------------------------
if st.button("🔮 Predict Price"):

    input_data = pd.DataFrame({
        'Company':[company],
        'Product':[product],
        'TypeName':[typename],
        'Inches':[inches],
        'ScreenResolution':[resolution],
        'Cpu':[cpu],
        'Ram':[ram],
        'Memory':[memory],
        'Gpu':[gpu],
        'OpSys':[opsys],
        'Weight':[weight]
    })

    categorical_cols = [
        'Company','Product','TypeName',
        'ScreenResolution','Cpu',
        'Memory','Gpu','OpSys'
    ]

    for col in categorical_cols:
        input_data[col] = encoders[col].transform(input_data[col])

    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)

    prediction = np.maximum(prediction,0)

    # Euro → INR
    price_inr = prediction[0] * 90

    st.markdown(f"""
    <div class="prediction-box">
        💰 Estimated Laptop Price <br><br>
        ₹ {price_inr:,.0f}
    </div>
    """, unsafe_allow_html=True)