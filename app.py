import joblib
import streamlit as st


# =========================
# Load Models & Vectorizer
# =========================
nb_model = joblib.load("models/naive_bayes.pkl")
svm_model = joblib.load("models/svm.pkl")
preprocessor = joblib.load("models/preprocessor.pkl")


# =========================
# Prediction Function
# =========================
def predict_review(model, text):
    vec = preprocessor.transform([text])
    pred = model.predict(vec)
    proba = model.predict_proba(vec)[0]

    label = "Real" if pred[0] == 1 else "Fake"
    confidence = max(proba) * 100

    return label, confidence


def show_prediction(model_name, model, text):
    label, confidence = predict_review(model, text)

    st.subheader(f"{model_name} Result")
    if label == "Real":
        st.success("Real Review")
    else:
        st.error("Fake Review")

    st.info(f"Confidence: {confidence:.2f}%")


# =========================
# UI CONFIG
# =========================
st.set_page_config(
    page_title="Fake Review Detector",
    page_icon="NLP",
    layout="centered",
)

st.title("Fake Product Review Detection System")
st.write("Enter a product review and choose a model to detect whether it is Fake or Real.")

st.divider()

# =========================
# INPUT
# =========================
user_input = st.text_area("Enter Review:", height=150)

col1, col2, col3 = st.columns(3)

with col1:
    nb_btn = st.button("Naive Bayes")

with col2:
    svm_btn = st.button("SVM")

with col3:
    clear_btn = st.button("Clear")


if clear_btn:
    st.rerun()


# =========================
# PREDICTION OUTPUT
# =========================
if nb_btn or svm_btn:
    if user_input.strip() == "":
        st.warning("Please enter a review first!")
    elif nb_btn:
        show_prediction("Naive Bayes", nb_model, user_input)
    elif svm_btn:
        show_prediction("SVM", svm_model, user_input)
