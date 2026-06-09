import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import pickle
import os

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

# Train model
model = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
model.fit(X_train, y_train)

# Evaluate
print(classification_report(y_test, model.predict(X_test)))

# Save model
os.makedirs('models', exist_ok=True)
with open('models/fraud_model.pkl', 'wb') as f:
    pickle.dump(model, f)

print("Model saved to models/fraud_model.pkl")