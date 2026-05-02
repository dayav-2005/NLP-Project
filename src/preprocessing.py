import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer


class TextPreprocessor:
    def __init__(self, max_features=5000):
        self.stop_words = set(ENGLISH_STOP_WORDS)
        self.vectorizer = TfidfVectorizer(max_features=max_features)

    # 1. Cleaning: Lowercase, Remove HTML, Punctuation, Extra Spaces
    def clean_text(self, text):
        text = str(text).lower()
        text = re.sub(r"<.*?>", "", text)
        text = re.sub(r"[^a-z\s]", "", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    # 2. Tokenization + Stopwords
    def preprocess_text(self, text):
        words = text.split()
        words = [word for word in words if word not in self.stop_words]
        return " ".join(words)

    # 3. Fit Transform (Training)
    def fit_transform(self, corpus):
        cleaned = [self.preprocess_text(self.clean_text(t)) for t in corpus]
        return self.vectorizer.fit_transform(cleaned)

    # transform (Inference) for GUI
    def transform(self, corpus):
        cleaned = [self.preprocess_text(self.clean_text(t)) for t in corpus]
        return self.vectorizer.transform(cleaned)
