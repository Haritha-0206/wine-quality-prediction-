import streamlit as st
import pandas as pd
import pickle
import base64

# =========================
# Page Configuration
# =========================
st.set_page_config(
    page_title="Wine Quality Prediction",
    layout="wide",
    page_icon="🍷"
)

# =========================
# Embedded Background Image (SVG – No external file)
# =========================
def add_wine_bg():
    svg = """
    <svg xmlns='3wine.jpeg' viewBox='0 0 1200 800'>
      <defs>
        <linearGradient id='bg' x1='0' y1='0' x2='0' y2='1'>
          <stop offset='0%' stop-color='#1a0505'/>
          <stop offset='100%' stop-color='#7b112c'/>
        </linearGradient>
      </defs>

      <rect width='1200' height='800' fill='url(#bg)'/>

      <!-- Wine Glass -->
      <ellipse cx='600' cy='500' rx='160' ry='200' fill='rgba(255,255,255,0.10)'/>
      <rect x='585' y='500' width='30' height='150' fill='rgba(255,255,255,0.15)'/>
      <rect x='520' y='650' width='160' height='18' rx='9' fill='rgba(255,255,255,0.15)'/>

      <text x='600' y='150'
            font-size='70'
            text-anchor='middle'
            fill='rgba(255,255,255,0.9)'
            font-family='Georgia'>
        🍷 Wine Quality Predictor
      </text>
    </svg>
    """
    encoded = base64.b64encode(svg.encode()).decode()

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: url("data:image/svg+xml;base64,{encoded}");
            background-size: cover;
            background-position: center;
        }}

        h1,h2,h3,h4,h5,h6,p,label {{
            color: white !important;
        }}

        .stButton>button {{
            background-color: #a61c3c;
            color: white;
            border-radius: 12px;
            border: none;
            padding: 0.6em 2em;
            font-size: 16px;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

add_wine_bg()

# =========================
# Load Model & Scaler
# =========================
scaler = pickle.load(open("scaler_model.sav", "rb"))
model = pickle.load(open("finalized_model_LogReg.sav", "rb"))

# =========================
# App UI
# =========================
st.title("🍷 Wine Quality Prediction")

col1, col2 = st.columns(2)

with col1:
    fixed_acidity = st.number_input("Fixed Acidity", 0.0, 20.0, 7.4)
    volatile_acidity = st.number_input("Volatile Acidity", 0.0, 2.0, 0.7)
    citric_acid = st.number_input("Citric Acid", 0.0, 1.0, 0.0)
    residual_sugar = st.number_input("Residual Sugar", 0.0, 10.0, 0.6)
    chlorides = st.number_input("Chlorides", 0.0, 1.0, 0.09)
    free_sulfur = st.number_input("Free Sulfur Dioxide", 0.0, 100.0, 15.0)

with col2:
    total_sulfur = st.number_input("Total Sulfur Dioxide", 0.0, 300.0, 98.0)
    density = st.number_input("Density", 0.9, 1.5, 1.0)
    ph = st.number_input("pH", 0.0, 14.0, 3.0)
    sulphates = st.number_input("Sulphates", 0.0, 5.0, 0.6)
    alcohol = st.number_input("Alcohol", 0.0, 20.0, 10.0)

# =========================
# Prediction
# =========================
if st.button("🍷 Predict Wine Quality"):
    data = pd.DataFrame([[
        fixed_acidity, volatile_acidity, citric_acid,
        residual_sugar, chlorides, free_sulfur,
        total_sulfur, density, ph, sulphates, alcohol
    ]], columns=[
        'fixed acidity', 'volatile acidity', 'citric acid',
        'residual sugar', 'chlorides', 'free sulfur dioxide',
        'total sulfur dioxide', 'density', 'pH',
        'sulphates', 'alcohol'
    ])

    scaled_data = scaler.transform(data)
    prediction = model.predict(scaled_data)

    st.success(f"✅ Predicted Wine Quality: **{int(prediction[0])}**")
