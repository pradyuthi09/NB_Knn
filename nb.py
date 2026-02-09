import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import GaussianNB, MultinomialNB, BernoulliNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------
# PAGE DESIGN
# ----------------------------
st.set_page_config(page_title="AI News Authenticity Analyzer", page_icon="📰", layout="wide")

st.title("📰 AI News Authenticity Analyzer")
st.caption("Detect Fake vs Real News using Naive Bayes Machine Learning Models")

# ----------------------------
# DATASET
# ----------------------------
data = {
    "text": [
        "Government announces new education policy for 2026",
        "Scientists discovered water on Mars confirmed by NASA",
        "Celebrity says aliens live inside the moon",
        "Doctors warn against viral WhatsApp medicine cure",
        "Fake news claims eating chocolate cures cancer",
        "New technology startup launches AI assistant in India",
        "Click here to win free iPhone now",
        "Breaking: stock market reaches record high",
        "Secret pill melts fat overnight doctors shocked",
        "Prime minister meets global leaders for climate summit",
        "Miracle herb grows hair in 2 days guaranteed",
        "Researchers develop new vaccine for dengue fever"
    ],
    "label": [1,1,0,1,0,1,0,1,0,1,0,1]  # 1 = Real, 0 = Fake
}

df = pd.DataFrame(data)

# ----------------------------
# VECTORIZE TEXT
# ----------------------------
vectorizer = TfidfVectorizer(stop_words="english")
X = vectorizer.fit_transform(df["text"])
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# ----------------------------
# SIDEBAR MODEL SELECTION
# ----------------------------
st.sidebar.header("⚙ Model Settings")

model_choice = st.sidebar.selectbox(
    "Choose Naive Bayes Type",
    ["Gaussian NB", "Multinomial NB", "Bernoulli NB"]
)

# ----------------------------
# TRAIN MODEL BASED ON CHOICE
# ----------------------------
if model_choice == "Gaussian NB":
    model = GaussianNB()
    model.fit(X_train.toarray(), y_train)
    y_pred = model.predict(X_test.toarray())

elif model_choice == "Multinomial NB":
    model = MultinomialNB()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

else:
    model = BernoulliNB()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

# ----------------------------
# USER INPUT PANEL
# ----------------------------
st.subheader("📝 Analyze a News Article")

user_text = st.text_area("Paste News Headline or Article")

if st.button("Analyze News"):
    if user_text.strip() != "":
        input_vec = vectorizer.transform([user_text])

        if model_choice == "Gaussian NB":
            prediction = model.predict(input_vec.toarray())[0]
            prob = model.predict_proba(input_vec.toarray())[0]
        else:
            prediction = model.predict(input_vec)[0]
            prob = model.predict_proba(input_vec)[0]

        st.subheader("🔍 Prediction")

        if prediction == 1:
            st.success("✅ This appears to be REAL News")
        else:
            st.error("🚨 This appears to be FAKE News")

        st.write(f"Confidence: **{max(prob)*100:.2f}%**")

# ----------------------------
# PERFORMANCE SECTION
# ----------------------------
st.subheader("📊 Model Performance")

st.write(f"Accuracy: **{accuracy*100:.2f}%**")

# Classification Report
report = classification_report(y_test, y_pred, output_dict=True)
report_df = pd.DataFrame(report).transpose()
st.dataframe(report_df)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
ax.set_xlabel("Predicted")
ax.set_ylabel("Actual")
st.pyplot(fig)

# ----------------------------
# DATASET PREVIEW
# ----------------------------
with st.expander("📂 View Training Dataset"):
    st.dataframe(df)

st.markdown("---")
st.markdown("Professional NLP Project — Naive Bayes Text Classification")
