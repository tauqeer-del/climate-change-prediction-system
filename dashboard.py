import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor

st.title("🌍 Climate Change Prediction Dashboard")

data = pd.read_csv("data/climate_data.csv")

X = data[['Year', 'Humidity', 'CO2', 'Precipitation']]
y = data['Temperature']

model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X, y)

year = st.slider("Select Future Year", 2025, 2040)
humidity = st.slider("Humidity", 60, 80)
co2 = st.slider("CO₂ Level", 400, 460)
rain = st.slider("Precipitation", 100, 140)

prediction = model.predict([[year, humidity, co2, rain]])

st.subheader(f"🌡️ Predicted Temperature: {prediction[0]:.2f} °C")

fig = px.line(data, x='Year', y='Temperature', title="Historical Climate Trend")
st.plotly_chart(fig)
