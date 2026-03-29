import sqlite3
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="SLR Analysis", layout="wide")

st.title("📊 Monthly Maintenance Cost Analysis")
st.markdown("**Simple Linear Regression (SLR) using SQLite data**")

# Load database safely
try:
    conn = sqlite3.connect("maintenance.db")
    df = pd.read_sql("SELECT * FROM maintenance", conn)
    df.columns = [col.lower() for col in df.columns]
except Exception as e:
    st.error(f"Database error: {e}")
    st.stop()

# Sidebar control (nice touch)
x_value = st.sidebar.slider("Select Machine Hours (X)", 100, 300, 260)

st.subheader("📂 Raw Data")
st.dataframe(df)

# Month order
month_order = ["Jan","Feb","Mar","Apr","May","Jun",
               "Jul","Aug","Sep","Oct","Nov","Dec"]

# Run regression
results = []

for month, group in df.groupby("month"):
    x = group["machine_hours"].values
    y = group["maintenance_cost"].values
    
    b = np.cov(x, y, bias=True)[0,1] / np.var(x)
    a = y.mean() - b * x.mean()
    r = np.corrcoef(x, y)[0,1]
    
    y_pred = a + b * x_value
    
    results.append({
        "Month": month,
        "Intercept (a)": a,
        "Slope (b)": b,
        "Correlation (R)": r,
        f"Predicted Cost (X={x_value})": y_pred
    })

results_df = pd.DataFrame(results)

# Sort months
results_df["Month"] = pd.Categorical(results_df["Month"], categories=month_order, ordered=True)
results_df = results_df.sort_values("Month")

st.subheader("📈 Regression Results")
st.dataframe(results_df.round(4))

# Plot
st.subheader("📊 Predicted Cost Trend")

fig, ax = plt.subplots()
ax.plot(results_df["Month"], results_df.iloc[:, -1], marker='o')
ax.set_xlabel("Month")
ax.set_ylabel("Predicted Cost")
ax.set_title(f"Predicted Maintenance Cost at X = {x_value}")
ax.grid()

st.pyplot(fig)
