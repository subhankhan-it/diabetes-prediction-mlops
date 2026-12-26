import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Diabetes Risk Prediction", page_icon="🩺")
st.title("🩺 Diabetes Risk Prediction")
st.warning("Educational project only. This is not a medical diagnosis. Please see a doctor for health advice.")

with st.form("person"):
    left, right = st.columns(2)
    gender = left.selectbox("Gender", ["female", "male"])
    age = right.number_input("Age (years)", min_value=20, max_value=100, value=40)
    height = left.number_input("Height (cm)", min_value=120.0, max_value=220.0, value=165.0)
    weight = right.number_input("Weight (kg)", min_value=30.0, max_value=230.0, value=70.0)
    active = left.radio("Do you exercise or play sports?", ["Yes", "No"], horizontal=True)
    smoke = right.radio("Smoked 100+ cigarettes in your life?", ["No", "Yes"], horizontal=True)

    st.caption("Optional: leave these empty if you do not know them")
    c1, c2 = st.columns(2)
    systolic = c1.number_input("Systolic BP (upper number)", min_value=70, max_value=250, value=None)
    diastolic = c2.number_input("Diastolic BP (lower number)", min_value=30, max_value=150, value=None)
    total = c1.number_input("Total cholesterol (mg/dL)", min_value=40, max_value=580, value=None)
    hdl = c2.number_input("HDL cholesterol (mg/dL)", min_value=8, max_value=190, value=None)
    submitted = st.form_submit_button("Predict", type="primary")

if submitted:
    bmi = round(weight / (height / 100) ** 2, 1)
    person = {
        "Gender": gender, "Age": age, "BMI": bmi, "PhysActive": active, "Smoke100": smoke,
        "BPSysAve": systolic, "BPDiaAve": diastolic,
        "TotChol": round(total / 38.67, 2) if total else None,
        "DirectChol": round(hdl / 38.67, 2) if hdl else None,
    }
    try:
        with st.spinner("Asking the model..."):
            response = requests.post(f"{API_URL}/predict", json=person, timeout=90)
    except requests.RequestException:
        st.error("The API is not reachable. Please check that it is running.")
        st.stop()

    if response.status_code == 422:
        for error in response.json()["detail"]:
            st.error(f"{error['loc'][-1]}: {error['msg']}")
    elif response.ok:
        answer = response.json()
        show = st.error if answer["prediction"] == 1 else st.success
        show(f"**{answer['result']}**")
        a, b, c = st.columns(3)
        a.metric("Model probability", f"{answer['probability']:.1%}")
        b.metric("Decision threshold", f"{answer['threshold']:.0%}")
        c.metric("BMI", bmi)
        st.caption(f"Model version {answer['model_version']}. {answer['note']}")
    else:
        st.error(f"API error: {response.status_code}")
