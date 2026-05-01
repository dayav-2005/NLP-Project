import joblib
import pandas as pd
from models.LSTM import train_lstm
from src.preprocessing import TextPreprocessor
from sklearn.model_selection import train_test_split
from models.DT import train_decision_tree
from models.NB import train_naive_bayes
from models.LR import train_logistic_regression
from models.SVM import train_svm
from utils.model_utils import save_model


# =========================
# 1. Load Dataset
# =========================
df = pd.read_csv('Data/all_kindle_review.csv')

df = df[['reviewText', 'rating']]
df = df.dropna()
df = df[df['rating'] != 3]
df['label'] = (df['rating'] >= 4).astype(int)


# =========================
# 2. Features & Labels
# =========================
X = df['reviewText']
y = df['label']



X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("✔ Train size:", len(X_train_raw))
print("✔ Test size:", len(X_test_raw))


# =========================
# 4. Preprocessing + TF-IDF (للـ ML Models فقط)
# =========================
preprocessor = TextPreprocessor(max_features=5000)

X_train = preprocessor.fit_transform(X_train_raw)   # fit على train بس
X_test  = preprocessor.transform(X_test_raw)        # transform بس على test

print("✔ TF-IDF Feature shape:", X_train.shape)


# =========================
# 5. Train Naive Bayes
# =========================
nb_model = train_naive_bayes(X_train, X_test, y_train, y_test)


# =========================
# 6. Train Logistic Regression
# =========================
lr_model = train_logistic_regression(X_train, X_test, y_train, y_test)


# =========================
# 7. Train SVM
# =========================
svm_model = train_svm(X_train, X_test, y_train, y_test)
dt_model = train_decision_tree(X_train, X_test, y_train, y_test)

# =========================
# 8. Train LSTM (raw text)
# =========================
lstm_model, lstm_tokenizer = train_lstm(X_train_raw, X_test_raw, y_train, y_test)

lstm_model.save("models/lstm_model.keras")            
joblib.dump(lstm_tokenizer, "models/lstm_tokenizer.pkl")
print("✔ LSTM saved")


# =========================
# 10. Save ML Models + Vectorizer
# =========================
save_model(nb_model,    "models/naive_bayes.pkl")
save_model(lr_model,    "models/logistic_regression.pkl")
save_model(svm_model,   "models/svm.pkl")
save_model(dt_model, "models/decision_tree.pkl")
save_model(preprocessor.vectorizer, "models/vectorizer.pkl")

print("✔ All models & vectorizer saved successfully")