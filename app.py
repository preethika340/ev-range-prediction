import json
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from train import ROOT, predict

st.set_page_config(page_title="EV Range Prediction", page_icon="🔋")
model = json.loads((ROOT / "docs" / "model.js").read_text().split("=", 1)[1].strip().rstrip(";"))

st.title("AI-Based EV Range Prediction")
battery = st.slider("Battery percentage", 0, 100, 80)
speed = st.slider("Average speed (km/h)", 15, 100, 40)
temp = st.slider("Temperature (°C)", 5, 45, 30)
km = predict(model, battery, speed, temp)
st.metric("Predicted remaining range", f"{km:.0f} km")

trip = st.number_input("Trip distance (km)", 0, 1000, 100)
if km * 0.85 >= trip:
    st.success("You can make this trip with at least 15% of your range spare.")
elif km >= trip:
    st.warning("This is close to your limit. Plan a charging stop.")
else:
    st.error("Charge before you leave.")

levels = np.arange(0, 101)
fig, ax = plt.subplots()
ax.plot(levels, [predict(model, b, speed, temp) for b in levels])
ax.scatter([battery], [km])
ax.set(xlabel="Battery percentage (%)", ylabel="Range (km)",
       title="Range at different battery levels")
st.pyplot(fig)
st.caption(f"Trained on synthetic data. Test error: {model['mae']} km, R² {model['r2']}.")
