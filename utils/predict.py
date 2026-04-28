def predict_review(model, vectorizer, text):
    processed = vectorizer.transform([text])
    pred = model.predict(processed)
    return "Real" if pred[0] == 1 else "Fake"