import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="US Hub Flight Delay Predictor", page_icon="✈️", layout="centered")

@st.cache_resource
def load_artifact():
    return joblib.load("models/best_flight_delay_model.joblib")

artifact = load_artifact()
model = artifact["model"]
threshold = artifact["threshold"]
airports_df = pd.DataFrame(artifact["airports_ref"]).set_index("iata")

st.title("✈️ US Hub Flight Delay Risk Predictor")
st.caption(
    f"Active Model: **{artifact['model_name']}** | "
    f"Test ROC-AUC: **{artifact['test_roc_auc']:.3f}** | "
    f"Calibrated Alert Threshold: **{threshold:.2f}**"
)

col1, col2 = st.columns(2)
with col1:
    hub_iata = st.selectbox("Hub Airport (IATA)", options=list(airports_df.index), index=0)
    airline_code = st.selectbox("Airline ICAO Prefix", ["AAL", "DAL", "UAL", "SWA", "JBU", "ASA", "SKW", "ENY", "EDV", "RPA", "NKS", "FFT", "BAW", "OTHER"])
    aircraft_type = st.selectbox("Aircraft Type", ["A21N", "B738", "CRJ9", "E75L", "A320", "B772", "BCS3", "OTHER"])
    board_type = st.selectbox("Flight Board Category", ["Arrivals", "Departures", "En Route/Scheduled", "Scheduled Departures"])

with col2:
    dep_hour_local = st.slider("Local Departure Hour (0–23)", 0, 23, 17)
    is_international = st.checkbox("International Route (4-letter ICAO)", value=False)
    wind_kt = st.slider("Sustained Wind Speed (knots)", 0, 50, 14)
    gust_kt = st.slider("Wind Gust Speed (knots)", wind_kt, 65, max(wind_kt, 22))

col3, col4, col5 = st.columns(3)
with col3:
    temp_c = st.number_input("Temperature (°C)", min_value=-30, max_value=45, value=15)
with col4:
    dewpoint_c = st.number_input("Dewpoint (°C)", min_value=-35, max_value=40, value=10)
with col5:
    has_precip = st.selectbox("Active Precipitation (METAR)", options=[0, 1], format_func=lambda x: "Yes (RA/SN/TS)" if x == 1 else "No")

elevation_ft = int(airports_df.loc[hub_iata, "elevation_ft"])
runway_count = int(airports_df.loc[hub_iata, "runway_count"])
is_peak_hour = int(14 <= dep_hour_local <= 21)
temp_dew_spread = temp_c - dewpoint_c

input_df = pd.DataFrame([{
    "hub_iata": hub_iata,
    "airline_code": airline_code,
    "aircraft_type": aircraft_type,
    "board_type": board_type,
    "dep_hour_local": float(dep_hour_local),
    "is_peak_hour": is_peak_hour,
    "is_international": int(is_international),
    "wind_kt": wind_kt,
    "gust_kt": gust_kt,
    "temp_c": temp_c,
    "dewpoint_c": dewpoint_c,
    "temp_dew_spread": temp_dew_spread,
    "has_precip": has_precip,
    "elevation_ft": elevation_ft,
    "runway_count": runway_count,
}])

if st.button("Predict Delay Risk", type="primary", use_container_width=True):
    prob = float(model.predict_proba(input_df)[0, 1])
    is_alert = prob >= threshold

    st.divider()
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted Delay Probability", f"{prob * 100:.1f}%")
    m2.metric("Hub Elevation / Runways", f"{elevation_ft:,} ft / {runway_count}")
    m3.metric("Temp–Dewpoint Spread", f"{temp_dew_spread} °C")

    if is_alert:
        st.error(f"**HIGH DELAY RISK** — Probability ({prob:.1%}) exceeds the calibrated alert threshold ({threshold:.1%}).")
    else:
        st.success(f"**ON-TIME / LOW RISK** — Probability ({prob:.1%}) is below the alert threshold ({threshold:.1%}).")
