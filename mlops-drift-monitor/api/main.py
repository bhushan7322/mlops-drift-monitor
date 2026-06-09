from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import pandas as pd

# Load model
with open("models/fraud_model.pkl", "rb") as f:
    model = pickle.load(f)

app = FastAPI(title="Fraud Detection API")

# Define input schema
class Transaction(BaseModel):
    transaction_amount: float
    transaction_hour: int
    days_since_last_transaction: float
    customer_age: int
    num_transactions_last_7days: int

@app.get("/")
def root():
    return {"status": "Fraud Detection API is running"}

@app.post("/predict")
def predict(transaction: Transaction):
    features = pd.DataFrame([{
        "transaction_amount": transaction.transaction_amount,
        "transaction_hour": transaction.transaction_hour,
        "days_since_last_transaction": transaction.days_since_last_transaction,
        "customer_age": transaction.customer_age,
        "num_transactions_last_7days": transaction.num_transactions_last_7days
    }])

    prediction = model.predict(features)[0]
    probability = model.predict_proba(features)[0][1]

    return {
        "is_fraud": bool(prediction),
        "fraud_probability": round(float(probability), 4)
    }