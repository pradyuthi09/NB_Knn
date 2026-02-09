import streamlit as st
import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

# ---------------------------------
# PAGE SETTINGS
# ---------------------------------
st.set_page_config(page_title="Diabetes Prediction", page_icon="🩺")

st.title("🩺 Diabetes Prediction using KNN Classifier")
st.write("This application predicts whether a person is **Diabetic or Healthy** using Machine Learning.")

# ---------------------------------
# DATASET (Synthetic medical dataset)
# ---------------------------------
data = {
    "Glucose": [85, 140, 150, 90, 120, 180, 200, 95, 130, 170, 88, 145, 160, 100, 110],
    "BloodPressure": [70, 80, 85, 65, 75, 90, 95, 68, 78, 88, 72, 82, 84, 69, 74],
    "BMI": [22, 30, 32, 24, 28, 35, 38, 23, 29, 34, 21, 31, 33, 25, 27],
    "Insulin": [80, 130, 150, 85, 120, 200, 220, 90, 140, 180, 78, 135, 160, 95, 110],
    "Age": [25, 45, 50, 28, 35, 55, 60, 27, 40, 52, 23, 48, 53, 30, 33],
    "Diabetes": [0,1,1,0,0,1,1,0,1,1,0,1,1,0,0]  # 1 = Diabetic, 0 = Healthy
}

df = pd.DataFrame(data)

# ---------------------------------
# MODEL TRAINING
# ---------------------------------
X = df.drop("Diabetes", axis=1)
y = df["Diabetes"]

# Scaling important for KNN
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.25, random_state=42
)

# KNN Classifier
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)

# Predictions on test data
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred, output_dict=True)

# ---------------------------------
# USER INPUT
# ---------------------------------
st.sidebar.header("Enter Patient Details")

glucose = st.sidebar.slider("Glucose Level", 70, 220, 120)
bp = st.sidebar.slider("Blood Pressure", 60, 110, 75)
bmi = st.sidebar.slider("BMI", 18, 45, 26)
insulin = st.sidebar.slider("Insulin Level", 70, 250, 110)
age = st.sidebar.slider("Age", 18, 80, 35)

input_data = pd.DataFrame({
    "Glucose": [glucose],
    "BloodPressure": [bp],
    "BMI": [bmi],
    "Insulin": [insulin],
    "Age": [age]
})

# Scale input
input_scaled = scaler.transform(input_data)

prediction = model.predict(input_scaled)[0]

# ---------------------------------
# OUTPUT
# ---------------------------------
st.subheader("Prediction Result")

if prediction == 1:
    st.error("⚠️ High chance of Diabetes detected")
else:
    st.success("✅ Person is Healthy")

# ---------------------------------
# MODEL PERFORMANCE
# ---------------------------------
st.subheader("📊 Model Performance")

st.write(f"**Accuracy:** {accuracy*100:.2f}%")

st.write("### Classification Report")

report_df = pd.DataFrame(report).transpose()
st.dataframe(report_df)

# ---------------------------------
# DATA VIEW
# ---------------------------------
with st.expander("View Training Data"):
    st.dataframe(df)

st.markdown("---")
st.markdown("KNN Classification Medical Diagnosis Project")
