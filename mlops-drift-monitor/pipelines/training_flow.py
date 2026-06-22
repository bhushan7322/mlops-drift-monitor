from prefect import flow, task
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score, accuracy_score
import pickle
import os
import mlflow
import mlflow.sklearn


@task
def generate_data():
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
    return data


@task
def split_data(data):
    X = data.drop('is_fraud', axis=1)
    y = data['is_fraud']
    return train_test_split(X, y, test_size=0.2, random_state=42)


@task
def train_model(X_train, y_train):
    model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    model.fit(X_train, y_train)
    return model


@task
def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    print(classification_report(y_test, y_pred))
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1 Score: {f1:.4f}")
    return accuracy, f1


@task
def save_and_log_model(model, accuracy, f1):
    mlflow.set_experiment("fraud-detection")
    with mlflow.start_run():
        mlflow.log_param("n_estimators", 100)
        mlflow.log_param("class_weight", "balanced")
        mlflow.log_metric("accuracy", accuracy)
        mlflow.log_metric("f1_score", f1)

        os.makedirs('models', exist_ok=True)
        with open('models/fraud_model.pkl', 'wb') as f:
            pickle.dump(model, f)

        mlflow.sklearn.log_model(model, "model")
    print("Model saved and logged to MLflow")


@flow(name="fraud-detection-training-flow")
def training_pipeline():
    data = generate_data()
    X_train, X_test, y_train, y_test = split_data(data)
    model = train_model(X_train, y_train)
    accuracy, f1 = evaluate_model(model, X_test, y_test)
    save_and_log_model(model, accuracy, f1)


if __name__ == "__main__":
    training_pipeline.serve(
    name="fraud-detection-daily",
        cron="0 9 * * *"  # runs every day at 9 AM
    )