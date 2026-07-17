import streamlit as st
import joblib
import numpy as np

# ---------------------- Page Configuration ----------------------
st.set_page_config(
    page_title="Diabetes Prediction System",
    page_icon="🩺",
    layout="wide"
)

# ---------------------- Custom CSS ----------------------
st.markdown("""
<style>

.main{
    background-color:#f5f7fa;
}

h1{
    color:#1565C0;
    text-align:center;
}

.stButton>button{
    width:100%;
    background:linear-gradient(90deg,#1565C0,#42A5F5);
    color:white;
    font-size:20px;
    border-radius:10px;
    height:3.3em;
    border:none;
}

.stButton>button:hover{
    background:linear-gradient(90deg,#0D47A1,#1E88E5);
    color:white;
}

.box{
    background-color:white;
    padding:20px;
    border-radius:15px;
    box-shadow:0px 3px 12px rgba(0,0,0,0.15);
}

.footer{
    text-align:center;
    color:gray;
    font-size:16px;
}

</style>
""", unsafe_allow_html=True)

# ---------------------- Load Model ----------------------
from pathlib import Path

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "logistic_model.pkl"
model = joblib.load(MODEL_PATH)
# ---------------------- Header ----------------------
st.markdown("<h1>🩺 Diabetes Prediction System</h1>", unsafe_allow_html=True)

st.markdown(
"""
<center>
AI Powered Logistic Regression Model
</center>
""",
unsafe_allow_html=True)

st.write("")

# ---------------------- Layout ----------------------
col1, col2 = st.columns([2,1])

with col1:

    st.markdown('<div class="box">', unsafe_allow_html=True)

    st.subheader("📋 Patient Information")

    c1, c2 = st.columns(2)

    with c1:
        pregnancies = st.number_input("Pregnancies",0,20)
        glucose = st.number_input("Glucose",0,300)
        blood_pressure = st.number_input("Blood Pressure",0,200)
        skin_thickness = st.number_input("Skin Thickness",0,100)

    with c2:
        insulin = st.number_input("Insulin",0,900)
        bmi = st.number_input("BMI",0.0,70.0)
        dpf = st.number_input("Diabetes Pedigree Function",0.0,3.0)
        age = st.number_input("Age",1,120)

    st.markdown("</div>", unsafe_allow_html=True)

with col2:

    st.markdown('<div class="box">', unsafe_allow_html=True)

    st.subheader("ℹ About")

    st.info("""
This application predicts whether a patient is likely to have diabetes using a Logistic Regression model.

Fill in all patient details and click **Predict**.
""")

    st.markdown("</div>", unsafe_allow_html=True)

st.write("")

# ---------------------- Prediction ----------------------
# ---------------------- Prediction ----------------------
if st.button("🔍 Predict Diabetes"):

    features = np.array([[pregnancies,
                          glucose,
                          blood_pressure,
                          skin_thickness,
                          insulin,
                          bmi,
                          dpf,
                          age]])

    prediction = model.predict(features)
    probability = model.predict_proba(features)

    st.write("---")

    if prediction[0] == 1:
        st.error("### ⚠ High Risk of Diabetes")
        st.write(f"### Probability: {probability[0][1] * 100:.2f}%")
    else:
        st.success("### ✅ Low Risk of Diabetes")
        st.write(f"### Probability: {probability[0][0] * 100:.2f}%")

# ---------------------- Footer ----------------------
st.write("---")

st.markdown(
"""
<div class="footer">

Developed using ❤️ Streamlit | Machine Learning | Logistic Regression

</div>
""",
unsafe_allow_html=True)
