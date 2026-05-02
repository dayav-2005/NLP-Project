import pandas as pd
from sklearn.model_selection import train_test_split

from models.NB import train_naive_bayes
from models.SVM import train_svm
from src.preprocessing import TextPreprocessor
from utils.model_utils import save_model


# =========================
# 1. Load Dataset
# =========================
df = pd.read_csv("Data/all_kindle_review.csv")

# keep only needed columns
df = df[["reviewText", "rating"]]

# remove nulls
df = df.dropna()

# remove neutral reviews
df = df[df["rating"] != 3]

# create label (binary classification)
df["label"] = (df["rating"] >= 4).astype(int)


# =========================
# 2. Features & Labels
# =========================
X = df["reviewText"]
y = df["label"]


# =========================
# 3. Preprocessing + TF-IDF
# =========================
preprocessor = TextPreprocessor(max_features=5000)

X_features = preprocessor.fit_transform(X)

print("Feature shape:", X_features.shape)


# =========================
# 4. Train / Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X_features,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)


# =========================
# 5. Train Models
# =========================
nb_model = train_naive_bayes(X_train, X_test, y_train, y_test)
svm_model = train_svm(X_train, X_test, y_train, y_test)


# =========================
# 6. Save Models + Vectorizer
# =========================
save_model(nb_model, "models/naive_bayes.pkl")
save_model(svm_model, "models/svm.pkl")
save_model(preprocessor.vectorizer, "models/vectorizer.pkl")
save_model(preprocessor, "models/preprocessor.pkl")

print("Models, Vectorizer & Preprocessor saved successfully")
