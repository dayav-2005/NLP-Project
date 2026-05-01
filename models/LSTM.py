import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from sklearn.metrics import accuracy_score, classification_report
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences


# =========================
# Prepare Text for LSTM
# =========================
def prepare_lstm_data(X_train, X_test, max_words=10000, max_len=200):

    # ensure input is raw text
    X_train = X_train.astype(str)
    X_test = X_test.astype(str)

    tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
    tokenizer.fit_on_texts(X_train)

    X_train_seq = tokenizer.texts_to_sequences(X_train)
    X_test_seq = tokenizer.texts_to_sequences(X_test)

    X_train_pad = pad_sequences(X_train_seq, maxlen=max_len, padding='post', truncating='post')
    X_test_pad = pad_sequences(X_test_seq, maxlen=max_len, padding='post', truncating='post')

    return X_train_pad, X_test_pad, tokenizer


# =========================
# Build LSTM Model
# =========================
def build_lstm(max_words=10000, max_len=200):

    model = Sequential()

    model.add(Embedding(input_dim=max_words, output_dim=128))
    model.add(LSTM(128, return_sequences=False))
    model.add(Dropout(0.5))
    model.add(Dense(1, activation='sigmoid'))

    model.compile(
        loss='binary_crossentropy',
        optimizer='adam',
        metrics=['accuracy']
    )

    return model


# =========================
# Train LSTM
# =========================
def train_lstm(X_train, X_test, y_train, y_test):

    # force raw text (important fix)
    X_train = X_train.astype(str)
    X_test = X_test.astype(str)

    X_train_pad, X_test_pad, tokenizer = prepare_lstm_data(X_train, X_test)

    model = build_lstm()

    model.fit(
        X_train_pad,
        y_train,
        validation_data=(X_test_pad, y_test),
        epochs=3,
        batch_size=32,
        verbose=1
    )

    y_pred = (model.predict(X_test_pad) > 0.5).astype(int)

    print("\n=== LSTM Results ===")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    return model, tokenizer