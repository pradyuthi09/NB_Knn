import streamlit as st
import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error

# -----------------------------
# PAGE CONFIG
# -----------------------------
st.set_page_config(
    page_title="Student Marks Prediction",
    page_icon="📊",
    layout="centered"
)

st.title("📊 Student Marks Prediction (KNN Regression)")
st.write("Predicts the **Final Exam Marks** of a student using **K-Nearest Neighbors Regression**.")

# -----------------------------
# SAMPLE DATASET
# -----------------------------
data = {
    "Attendance": [85,60,90,70,40,95,50,80,30,88,76,65,92,55,73],
    "Study_Hours": [3,1,4,2,1,5,2,3,1,4,3,2,5,2,3],
    "Previous_Marks": [70,40,80,60,30,90,50,75,20,85,72,55,88,45,68],
    "Assignments": [1,0,1,1,0,1,0,1,0,1,1,0,1,0,1],
    "Final_Marks": [72,42,85,65,35,95,55,78,25,88,74,60,92,50,70]
}

df = pd.DataFrame(data)

# -----------------------------
# MODEL TRAINING
# -----------------------------
X = df.drop("Final_Marks", axis=1)
y = df["Final_Marks"]

# Scaling (VERY IMPORTANT FOR KNN)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# KNN Regression Model
model = KNeighborsRegressor(n_neighbors=3)
model.fit(X_train, y_train)

# Model evaluation
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

# -----------------------------
# SIDEBAR INPUT
# -----------------------------
st.sidebar.header("📥 Enter Student Details")

attendance = st.sidebar.slider("Attendance (%)", 0, 100, 75)
study_hours = st.sidebar.slider("Study Hours per Day", 0, 10, 3)
previous_marks = st.sidebar.slider("Previous Exam Marks", 0, 100, 65)

assignment = st.sidebar.selectbox(
    "Assignments Completed",
    ("Yes", "No")
)

assignment_value = 1 if assignment == "Yes" else 0

# -----------------------------
# PREDICTION
# -----------------------------
input_data = pd.DataFrame({
    "Attendance": [attendance],
    "Study_Hours": [study_hours],
    "Previous_Marks": [previous_marks],
    "Assignments": [assignment_value]
})

# Scale input
input_scaled = scaler.transform(input_data)

prediction = model.predict(input_scaled)[0]

# -----------------------------
# OUTPUT
# -----------------------------
st.subheader("📊 Predicted Final Marks")

st.success(f"🎯 Expected Score: **{prediction:.2f} / 100**")

if prediction >= 75:
    st.success("🌟 Excellent Performance Expected")
elif prediction >= 50:
    st.warning("🙂 Average Performance Expected")
else:
    st.error("⚠️ Student Needs Improvement")

# -----------------------------
# MODEL METRICS
# -----------------------------
st.info(f"📈 R² Score: **{r2:.2f}**")
st.info(f"📉 Mean Absolute Error: **{mae:.2f} marks**")

# -----------------------------
# DATASET VIEW
# -----------------------------
with st.expander("📂 View Training Dataset"):
    st.dataframe(df)

# -----------------------------
# FOOTER
# -----------------------------
st.markdown("---")
st.markdown("**KNN Regression based Student Marks Prediction App**")
st.markdown("Mini Machine Learning Project using Streamlit")
