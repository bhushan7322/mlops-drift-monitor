# 🔍 MLOps Fraud Detection Drift Monitor

A production-grade MLOps pipeline that trains a fraud detection model, serves it as a live REST API, tracks experiments, orchestrates automated retraining, and monitors for data drift — all containerized with Docker.

---

## 🏗️ Architecture

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   Data Layer    │────▶│   Model Layer   │────▶│   Serving Layer │
│                 │     │                 │     │                 │
│ Synthetic Fraud │     │ Random Forest   │     │ FastAPI REST API│
│ Transaction     │     │ Classifier      │     │ /predict        │
│ Data (5K rows)  │     │ (class_weight=  │     │ endpoint        │
│                 │     │  balanced)      │     │                 │
└─────────────────┘     └─────────────────┘     └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│ Drift Detection │     │   Experiment    │     │  Orchestration  │
│                 │     │   Tracking      │     │                 │
│ Evidently AI    │     │ MLflow UI       │     │ Prefect Flows   │
│ Per-column      │     │ Params, Metrics │     │ Daily Scheduled │
│ drift scores    │     │ Model Registry  │     │ Retraining      │
│ HTML Reports    │     │                 │     │                 │
└─────────────────┘     └─────────────────┘     └─────────────────┘
         │
         ▼
┌─────────────────┐
│ Docker          │
│                 │
│ Containerized   │
│ API deployment  │
│ runs anywhere   │
└─────────────────┘
```

---

## ⚙️ Tech Stack

| Layer | Tool |
|---|---|
| Model | Scikit-learn RandomForestClassifier |
| API Serving | FastAPI + Uvicorn |
| Experiment Tracking | MLflow |
| Pipeline Orchestration | Prefect |
| Drift Detection | Evidently AI |
| Containerization | Docker |
| Language | Python 3.12 |

---

## 🚀 Features

- **Fraud Detection Model** — RandomForest trained on 5,000 synthetic transactions with class balancing for imbalanced data (95/5 split)
- **Live REST API** — FastAPI endpoint accepts transaction data and returns fraud prediction + probability in real time
- **Experiment Tracking** — Every training run automatically logs parameters, accuracy, F1 score, and model artifacts to MLflow
- **Automated Pipeline** — Prefect orchestrates the full training pipeline as individual tracked tasks with a daily cron schedule
- **Drift Detection** — Evidently monitors incoming data distributions against training baseline and generates visual HTML reports with per-column drift scores
- **Dockerized** — Entire API is containerized and runs identically on any machine

---

## 📁 Project Structure

```
mlops-drift-monitor/
├── api/
│   └── main.py              # FastAPI app with /predict endpoint
├── models/
│   └── train.py             # Model training with MLflow logging
├── monitoring/
│   ├── drift_detector.py    # Evidently drift detection
│   └── reports/             # Generated HTML drift reports
├── pipelines/
│   └── training_flow.py     # Prefect orchestrated training pipeline
├── Dockerfile               # Container definition
├── requirements.txt         # Python dependencies
└── README.md
```

---

## 🛠️ Setup & Installation

### Prerequisites
- Python 3.12+
- Docker Desktop

### Local Setup

```bash
# Clone the repo
git clone https://github.com/bhushan7322/mlops-drift-monitor.git
cd mlops-drift-monitor

# Create virtual environment
conda create -n mlops-monitor python=3.12 -y
conda activate mlops-monitor

# Install dependencies
pip install -r requirements.txt
```

---

## ▶️ Running the Project

### 1. Train the Model
```bash
python models/train.py
```

### 2. Start the API
```bash
uvicorn api.main:app --reload
```
API available at: `http://127.0.0.1:8000/docs`

### 3. Make a Prediction
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
-H "Content-Type: application/json" \
-d '{
  "transaction_amount": 1500.00,
  "transaction_hour": 2,
  "days_since_last_transaction": 0.5,
  "customer_age": 25,
  "num_transactions_last_7days": 15
}'
```

### 4. View MLflow Dashboard
```bash
mlflow ui
```
Dashboard at: `http://127.0.0.1:5000`

### 5. Run Prefect Pipeline
```bash
export PREFECT_API_URL="http://127.0.0.1:4200/api"
prefect server start  # in a separate terminal
python pipelines/training_flow.py
```

### 6. Run Drift Detection
```bash
python monitoring/drift_detector.py
```

### 7. Run with Docker
```bash
docker build -t fraud-detection-api .
docker run -p 8000:8000 fraud-detection-api
```

---

## 📊 Sample Output

### API Prediction
```json
{
    "is_fraud": false,
    "fraud_probability": 0.04
}
```

### Drift Detection Report
```
Drift Detected: True
Drifted columns: 5/5 (100%)

Per-column drift scores:
  transaction_amount: 4.5142 (threshold: 0.1) — ⚠️  DRIFTED
  days_since_last_transaction: 0.8049 (threshold: 0.1) — ⚠️  DRIFTED
  customer_age: 1.3792 (threshold: 0.1) — ⚠️  DRIFTED
  num_transactions_last_7days: 6.7163 (threshold: 0.1) — ⚠️  DRIFTED
  transaction_hour: 0.6174 (threshold: 0.1) — ⚠️  DRIFTED

🚨 ALERT: Significant data drift detected! Model should be retrained.
```

---

## 🧠 Key MLOps Concepts Demonstrated

- **Model Serving** — wrapping ML models as production REST APIs
- **Experiment Tracking** — logging and comparing multiple training runs
- **Pipeline Orchestration** — breaking monolithic scripts into tracked, schedulable tasks
- **Data Drift Monitoring** — detecting when incoming data shifts away from training distribution
- **Containerization** — packaging apps for consistent deployment across environments

---

## 👤 Author

**Bhushan Nirmal**
- GitHub: [@bhushan7322](https://github.com/bhushan7322)
- LinkedIn: [bhushan-nirmal](https://linkedin.com/in/bhushan-nirmal-053533287)
- Email: bhushan234nirmal@gmail.com

## 🌐 Live Demo
- **Interactive Docs:** https://mlops-drift-monitor.onrender.com/docs#/default/predict_predict_post