from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, classification_report
from sklearn.svm import LinearSVC


def train_svm(X_train, X_test, y_train, y_test):
    base_model = LinearSVC(random_state=42)
    model = CalibratedClassifierCV(base_model)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print("\n=== SVM Results ===")
    print("Accuracy:", accuracy)
    print(classification_report(y_test, y_pred))

    return model
