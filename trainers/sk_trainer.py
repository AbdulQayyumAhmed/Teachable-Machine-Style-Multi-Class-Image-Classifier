# trainers/sk_trainer.py
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from pathlib import Path

def flatten_X(X):
    # X shape (N, H, W, C)
    N = X.shape[0]
    return X.reshape(N, -1)

def train_sklearn_models(X, y, out_dir='models', test_size=0.2, random_state=42):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    X_flat = flatten_X(X)
    X_train, X_test, y_train, y_test = train_test_split(X_flat, y, test_size=test_size, stratify=y, random_state=random_state)
    results = {}

    # Logistic Regression
    log = LogisticRegression(max_iter=1000, verbose=0)
    log.fit(X_train, y_train)
    y_pred = log.predict(X_test)
    results['logistic'] = {
        'model': log,
        'accuracy': accuracy_score(y_test, y_pred),
        'confusion_matrix': confusion_matrix(y_test, y_pred),
        'report': classification_report(y_test, y_pred, output_dict=True)
    }
    joblib.dump(log, Path(out_dir)/'logistic_regression.pkl')

    # Random Forest
    rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=random_state)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    results['rf'] = {
        'model': rf,
        'accuracy': accuracy_score(y_test, y_pred),
        'confusion_matrix': confusion_matrix(y_test, y_pred),
        'report': classification_report(y_test, y_pred, output_dict=True)
    }
    joblib.dump(rf, Path(out_dir)/'random_forest.pkl')

    # Save class mapping file
    return results
