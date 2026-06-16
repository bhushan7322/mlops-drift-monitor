import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score, accuracy_score
import pickle
import os
import mlflow
import mlflow.sklearn

# Start MLflow experiment
mlflow.set_experiment("fraud-detection")

with mlflow.start_run():

    # Generate synthetic fraud detection data
    np.random.seed(42)
    n_samples = 5000

    data = pd.DataFrame({
        'transaction_amount': np.random.exponential(100, n_samples),
        'transaction_hour': np.random.randint(0, 24, n_samples),
        'days_since_last_transaction': np.random.exponential(5, n_samples),
        'customer_age': np.random.randint(18, 80, n_samples),
        'num_transactions_last_7days': np.random.poisson(5, n_samples),
        'is_fraud': np.random.choice([0, 1], n_samples, p=[0.95, 0.05])
    })

    # Train/test split
    X = data.drop('is_fraud', axis=1)
    y = data['is_fraud']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Parameters
    n_estimators = 200
    mlflow.log_param("n_estimators", n_estimators)
    mlflow.log_param("class_weight", "balanced")
    mlflow.log_param("test_size", 0.2)

    # Train model
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=42, class_weight='balanced')
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)

    # Log metrics
    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("f1_score", f1)

    print(classification_report(y_test, y_pred))
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1 Score: {f1:.4f}")

    # Save and log model
    os.makedirs('models', exist_ok=True)
    with open('models/fraud_model.pkl', 'wb') as f:
        pickle.dump(model, f)

    mlflow.sklearn.log_model(model, "model")
    print("Model saved and logged to MLflow")