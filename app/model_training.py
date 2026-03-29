import joblib
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

FEATURE_ORDER = ['Gender', 'Married', 'Dependent', 'Education', 'Self_Employed',
                 'ApplicantIncome', 'CoapplicantIncome', 'LoanAmount',
                 'Loan_Amount_Term', 'Credit_History', 'Property_Area']

def get_candidate_models():
    """Return all models to compare, each with class_weight='balanced' for imbalance."""
    return {
        'Random Forest': RandomForestClassifier(
            n_estimators=100, class_weight='balanced', random_state=42),
        'Logistic Regression': LogisticRegression(
            class_weight='balanced', max_iter=1000, random_state=42),
        'Neural Network': MLPClassifier(
            hidden_layer_sizes=(64, 32), max_iter=500, random_state=42),
    }

def compare_models_cv(X, y, cv_folds=5):
    """Run k-fold cross-validation on all candidate models, return results dict."""
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
    results = {}
    models = get_candidate_models()

    for name, model in models.items():
        scores = cross_validate(
            model, X, y, cv=skf,
            scoring=['accuracy', 'precision', 'recall', 'f1'],
            return_train_score=False
        )
        results[name] = {
            'accuracy':  round(float(np.mean(scores['test_accuracy'])),  3),
            'precision': round(float(np.mean(scores['test_precision'])), 3),
            'recall':    round(float(np.mean(scores['test_recall'])),    3),
            'f1':        round(float(np.mean(scores['test_f1'])),        3),
            'accuracy_std': round(float(np.std(scores['test_accuracy'])), 3),
        }
    return results

def tune_best_model(X_train, y_train):
    """GridSearchCV hyperparameter tuning on Random Forest."""
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth':    [None, 10, 20],
        'min_samples_split': [2, 5],
    }
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    grid = GridSearchCV(
        RandomForestClassifier(class_weight='balanced', random_state=42),
        param_grid, cv=skf, scoring='f1', n_jobs=-1
    )
    grid.fit(X_train, y_train)
    return grid.best_estimator_, grid.best_params_

def train_model(data):
    """Full training pipeline: compare → tune → final fit → save artefacts."""
    X = data[FEATURE_ORDER]
    y = data['Loan_Status']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    # --- 1. Cross-validated model comparison ---
    cv_results = compare_models_cv(X, y)

    # --- 2. Tune best model (Random Forest) ---
    best_model, best_params = tune_best_model(X_train, y_train)

    # --- 3. Final evaluation on held-out test set ---
    y_pred = best_model.predict(X_test)
    metrics = {
        'accuracy':  round(float(accuracy_score(y_test, y_pred)),               3),
        'precision': round(float(precision_score(y_test, y_pred)),               3),
        'recall':    round(float(recall_score(y_test, y_pred)),                  3),
        'f1':        round(float(f1_score(y_test, y_pred)),                      3),
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
        'classification_report': classification_report(y_test, y_pred),
        'cv_results':  cv_results,
        'best_params': best_params,
        'feature_importance': dict(zip(
            FEATURE_ORDER,
            [round(float(v), 4) for v in best_model.feature_importances_]
        )),
        'class_distribution': y.value_counts().to_dict(),
    }

    # --- 4. Save ---
    joblib.dump(best_model, 'model.pkl')
    with open('model_metrics.json', 'w') as f:
        json.dump(metrics, f)

    return X_test, y_test, metrics
