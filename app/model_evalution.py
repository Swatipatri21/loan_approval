import joblib
import json
from sklearn.metrics import accuracy_score, classification_report

def evaluate_model(X_test, y_test):
    model  = joblib.load('model.pkl')
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report   = classification_report(y_test, y_pred)
    return accuracy, report

def load_metrics():
    """Load saved metrics from training."""
    try:
        with open('model_metrics.json') as f:
            return json.load(f)
    except FileNotFoundError:
        return None
