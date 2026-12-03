"""Simple local user interface; requires `streamlit` package."""
import requests
import streamlit as st

st.title("Next-Day Air Quality Risk (Learning Demo)")
st.caption("Synthetic practice data only — do not use for real environmental decisions.")
with st.form("prediction"):
    pm25 = st.number_input("Today's PM2.5", min_value=0.0, max_value=1000.0, value=65.0)
    temp = st.number_input("Temperature (°C)", min_value=-40.0, max_value=65.0, value=27.0)
    humidity = st.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=58.0)
    wind = st.number_input("Wind speed (km/h)", min_value=0.0, max_value=250.0, value=10.0)
    region = st.selectbox("Region", ["North", "South", "East", "West"])
    submitted = st.form_submit_button("Predict")
if submitted:
    try:
        response = requests.post("http://127.0.0.1:8000/predict", json={
            "pm25_today": pm25, "temperature_c": temp,
            "humidity_pct": humidity, "wind_kmh": wind, "region": region,
        }, timeout=8)
        response.raise_for_status()
        result = response.json()
        st.success(f"Predicted category: {result['label']}")
        st.write(f"Model-estimated risk score: {result['risk_probability']:.2f}")
        st.caption(result["disclaimer"])
    except requests.RequestException as exc:
        st.error(f"Cannot contact local API: {exc}")
