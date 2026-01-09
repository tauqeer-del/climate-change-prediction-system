import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import plotly.express as px

# Load data
data = pd.read_csv("data/climate_data.csv")

# Features & Target
X = data[['Year', 'Humidity', 'CO2', 'Precipitation']]
y = data['Temperature']

# Models
lr = LinearRegression()
rf = RandomForestRegressor(n_estimators=100, random_state=42)

lr.fit(X, y)
rf.fit(X, y)

# Future data
future = pd.DataFrame({
    'Year': [2025, 2030, 2035, 2040],
    'Humidity': [71, 72, 73, 74],
    'CO2': [420, 430, 440, 450],
    'Precipitation': [122, 125, 128, 130]
})

lr_pred = lr.predict(future)
rf_pred = rf.predict(future)

print("\n🌡️ Future Climate Predictions\n")
for i, year in enumerate(future['Year']):
    print(f"Year {year} | LR: {lr_pred[i]:.2f} °C | RF: {rf_pred[i]:.2f} °C")

# ------------------ STATIC GRAPH ------------------
plt.figure()
plt.plot(data['Year'], data['Temperature'], marker='o', label='Historical')
plt.plot(future['Year'], rf_pred, marker='x', label='Future (RF)')
plt.title("Climate Change Prediction")
plt.xlabel("Year")
plt.ylabel("Temperature (°C)")
plt.legend()
plt.show()

# ------------------ ANIMATED GRAPH ------------------
fig, ax = plt.subplots()
ax.set_xlim(1998, 2042)
ax.set_ylim(14, 18)

years = list(data['Year']) + list(future['Year'])
temps = list(data['Temperature']) + list(rf_pred)

line, = ax.plot([], [], lw=2, color='red')

def animate(i):
    line.set_data(years[:i], temps[:i])
    return line,

ani = animation.FuncAnimation(fig, animate, frames=len(years)+1, interval=500)
ax.set_title("Animated Climate Change Trend")
ax.set_xlabel("Year")
ax.set_ylabel("Temperature (°C)")
plt.show()

# ------------------ 3D INTERACTIVE GRAPH ------------------
fig3d = px.scatter_3d(
    data,
    x='Year',
    y='CO2',
    z='Temperature',
    color='Temperature',
    title="3D Climate Visualization (Year vs CO₂ vs Temp)"
)

fig3d.show()
