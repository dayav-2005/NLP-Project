import streamlit as st
import joblib
import torch
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences


# =========================
# Load ML Models
# =========================
@st.cache_resource
def load_ml_models():
    nb_model   = joblib.load("models/naive_bayes.pkl")
    lr_model   = joblib.load("models/logistic_regression.pkl")
    svm_model  = joblib.load("models/svm.pkl")
    dt_model = joblib.load("models/decision_tree.pkl")
    vectorizer = joblib.load("models/vectorizer.pkl")
    return nb_model, lr_model, svm_model, dt_model,vectorizer


# =========================
# Load LSTM Model
# =========================
@st.cache_resource
def load_lstm():
    model     = load_model("models/lstm_model.keras")        
    tokenizer = joblib.load("models/lstm_tokenizer.pkl")
    return model, tokenizer



# Load everything
nb_model, lr_model, svm_model, dt_model, vectorizer = load_ml_models()
lstm_model, lstm_tokenizer                = load_lstm()


# =========================
# ML Prediction (NB / LR / SVM)
# =========================
def predict_ml(model, text):
    vec  = vectorizer.transform([text])
    pred = model.predict(vec)

    label = "Real ✅" if pred[0] == 1 else "Fake ❌"

    if hasattr(model, "predict_proba"):
        proba      = model.predict_proba(vec)[0]
        confidence = max(proba) * 100
    else:
        score      = model.decision_function(vec)[0]
        confidence = min(abs(score) * 100, 100)          # normalize SVM score

    return label, confidence


# =========================
# LSTM Prediction
# =========================
def predict_lstm(text):
    seq    = lstm_tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=200)

    pred = lstm_model.predict(padded)[0][0]

    label      = "Real ✅" if pred > 0.5 else "Fake ❌"
    confidence = pred * 100 if pred > 0.5 else (1 - pred) * 100

    return label, confidence


# =========================
# Result Display Helper
# =========================
def show_result(label, confidence, model_name):
    if "Real" in label:
        st.success(f"**{label}**")
    else:
        st.error(f"**{label}**")

    col_a, col_b = st.columns(2)
    col_a.metric("🤖 Model", model_name)
    col_b.metric("📊 Confidence", f"{confidence:.2f}%")

    st.progress(int(confidence))


# =========================
# UI Setup
# =========================
st.set_page_config(page_title="Fake Review Detector", page_icon="🧠", layout="centered")

st.title("🧠 Fake Product Review Detection System")
st.caption("Powered by NB · LR · SVM · LSTM · BERT")
st.divider()

user_input = st.text_area("✍️ Enter a product review:", height=160, placeholder="Type or paste a review here...")

st.divider()

# =========================
# Model Buttons
# =========================
col1, col2, col3, col4, col5, col6 = st.columns(6)

with col1:
    nb_btn = st.button("🔍 NB", use_container_width=True)
with col2:
    lr_btn = st.button("📊 LR", use_container_width=True)
with col3:
    svm_btn = st.button("⚡ SVM", use_container_width=True)
with col4:
    lstm_btn = st.button("🧠 LSTM", use_container_width=True)
with col5:
    dt_btn = st.button("🌳 DT")
with col6:
    clear_btn = st.button("🧹 Clear", use_container_width=True)


# =========================
# Clear
# =========================
if clear_btn:
    st.rerun()


# =========================
# Validation helper
# =========================
def check_input():
    if not user_input.strip():
        st.warning("⚠️ Please enter a review first!")
        return False
    return True


# =========================
# Predictions
# =========================
if nb_btn:
    if check_input():
        label, conf = predict_ml(nb_model, user_input)
        show_result(label, conf, "Naive Bayes")

if lr_btn:
    if check_input():
        label, conf = predict_ml(lr_model, user_input)
        show_result(label, conf, "Logistic Regression")

if svm_btn:
    if check_input():
        label, conf = predict_ml(svm_model, user_input)
        show_result(label, conf, "SVM")

if dt_btn:
    if check_input():
        label, conf = predict_ml(dt_model, user_input)
        show_result(label, conf, "Decision Tree")


if lstm_btn:
    if check_input():
        label, conf = predict_lstm(user_input)
        show_result(label, conf, "LSTM")
