import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

# 1. Page Configuration
st.set_page_config(page_title="Salary AI Predictor", layout="centered")
st.title("💰 AI Salary Predictor")

# 2. Load Data
@st.cache_data
def load_data():
    # Adjusted path based on your folder structure in screenshots
    df = pd.read_csv("expeience_salary.csv")
    return df

try:
    data = load_data()

    # 3. Model Training
    X = data[["yearsExperience"]] 
    y = data[["salary"]]
    model = LinearRegression()
    model.fit(X, y)

    # 4. Sidebar for User Input
    st.sidebar.header("Settings")
    exp_input = st.sidebar.slider("Years of Experience", 0.0, 25.0, 5.0)

    # 5. Prediction Logic
    prediction = model.predict([[exp_input]])[0][0]
    
    # --- NEW: MODEL STATISTICS SECTION ---
    st.subheader("📊 Model Statistics")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Model Slope (Coefficient)", f"{model.coef_[0][0]:.2f}")
        st.caption("Annual increase per year of experience")
    with col2:
        st.metric("Model Intercept", f"${model.intercept_[0]:,.2f}")
        st.caption("Starting salary (0 years experience)")

    st.write("---")

    # --- NEW: SALARY BAR & RESULT ---
    st.subheader(f"Results for {exp_input} Years")
    
    # Display the predicted salary as a large metric
    st.metric(label="Predicted Annual Salary", value=f"${prediction:,.2f}")
    
    # A "Green Bar" visual (using progress bar to simulate the salary range)
    # Max salary in your dataset is roughly $100k, let's use that as the 100% mark
    max_expected = 120000 
    bar_value = min(prediction / max_expected, 1.0)
    st.write("Salary Scale Relative to $120k Max:")
    st.progress(bar_value) 

    # 6. Visualization
    fig, ax = plt.subplots()
    ax.scatter(X, y, color='blue', alpha=0.4, label='Existing Data')
    ax.plot(X, model.predict(X), color='red', linewidth=2, label='Regression Trend')
    
    # Highlight the current prediction
    ax.scatter(exp_input, prediction, color='green', s=150, edgecolors='black', label='Your Prediction', zorder=5)
    
    ax.set_xlabel("Years of Experience")
    ax.set_ylabel("Salary ($)")
    ax.legend()
    st.pyplot(fig)

except FileNotFoundError:
    st.error("Could not find 'expeience_salary.csv'. Ensure the file is in the 'salary_prediction' folder.")