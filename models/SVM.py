from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report

def train_svm(X_train, X_test, y_train, y_test):

    model = LinearSVC()

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("\n=== SVM Results ===")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    return model