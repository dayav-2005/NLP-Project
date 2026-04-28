import streamlit as st
import joblib

# =========================
# Load Model & Vectorizer
# =========================
model = joblib.load("models/naive_bayes.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")


# =========================
# Prediction Function
# =========================
def predict_review(text):
    vec = vectorizer.transform([text])
    pred = model.predict(vec)
    proba = model.predict_proba(vec)[0]

    label = "Real ✅" if pred[0] == 1 else "Fake ❌"
    confidence = max(proba) * 100

    return label, confidence


# =========================
# UI CONFIG
# =========================
st.set_page_config(
    page_title="Fake Review Detector",
    page_icon="🧠",
    layout="centered"
)

st.title("🧠 Fake Product Review Detection System")
st.write("Enter a product review and the model will detect whether it is Fake or Real.")

st.divider()

# =========================
# INPUT
# =========================
user_input = st.text_area("✍️ Enter Review:", height=150)

col1, col2 = st.columns(2)

with col1:
    predict_btn = st.button("🔍 NB")

with col2:
    clear_btn = st.button("🧹 Clear")


if clear_btn:
    st.experimental_rerun()


# =========================
# PREDICTION OUTPUT
# =========================
if predict_btn:
    if user_input.strip() == "":
        st.warning("Please enter a review first!")
    else:
        label, confidence = predict_review(user_input)

        if "Real" in label:
            st.success(f"{label}")
        else:
            st.error(f"{label}")

        st.info(f"Confidence: {confidence:.2f}%")