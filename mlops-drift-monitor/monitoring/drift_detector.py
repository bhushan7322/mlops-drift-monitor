import pandas as pd
import numpy as np
import os
from evidently import Dataset, DataDefinition
from evidently.presets import DataDriftPreset
from evidently import Report


def generate_reference_data():
    """Original training data distribution"""
    np.random.seed(42)
    n_samples = 5000
    return pd.DataFrame({
        'transaction_amount': np.random.exponential(100, n_samples),
        'transaction_hour': np.random.randint(0, 24, n_samples),
        'days_since_last_transaction': np.random.exponential(5, n_samples),
        'customer_age': np.random.randint(18, 80, n_samples),
        'num_transactions_last_7days': np.random.poisson(5, n_samples),
    })


def generate_current_data(drifted=True):
    """New incoming data — drifted or normal"""
    np.random.seed(99)
    n_samples = 1000
    if drifted:
        return pd.DataFrame({
            'transaction_amount': np.random.exponential(500, n_samples),
            'transaction_hour': np.random.randint(0, 6, n_samples),
            'days_since_last_transaction': np.random.exponential(1, n_samples),
            'customer_age': np.random.randint(18, 30, n_samples),
            'num_transactions_last_7days': np.random.poisson(20, n_samples),
        })
    else:
        return pd.DataFrame({
            'transaction_amount': np.random.exponential(100, n_samples),
            'transaction_hour': np.random.randint(0, 24, n_samples),
            'days_since_last_transaction': np.random.exponential(5, n_samples),
            'customer_age': np.random.randint(18, 80, n_samples),
            'num_transactions_last_7days': np.random.poisson(5, n_samples),
        })


def run_drift_detection():
    reference_df = generate_reference_data()
    current_df = generate_current_data(drifted=True)

    # Define dataset
    definition = DataDefinition()
    reference_data = Dataset.from_pandas(reference_df, data_definition=definition)
    current_data = Dataset.from_pandas(current_df, data_definition=definition)

    # Run drift report
    report = Report(metrics=[DataDriftPreset()])
    result = report.run(reference_data=reference_data, current_data=current_data)

    # Save HTML report
    os.makedirs('monitoring/reports', exist_ok=True)
    result.save_html('monitoring/reports/drift_report.html')
    print("Drift report saved to monitoring/reports/drift_report.html")

    # Extract results
    result_dict = result.dict()
    metrics = result_dict.get('metrics', [])

    # Get drifted columns count from first metric
    drifted_count = 0
    total_columns = len(reference_df.columns)

    for metric in metrics:
        if metric['metric_name'].startswith('DriftedColumnsCount'):
            drifted_count = int(metric['value']['count'])
            drift_share = metric['value']['share']
            break

    drift_detected = drift_share >= 0.5

    print(f"\nDrift Detected: {drift_detected}")
    print(f"Drifted columns: {drifted_count}/{total_columns} ({drift_share:.0%})")

    # Print per-column drift scores
    print("\nPer-column drift scores:")
    for metric in metrics:
        if metric['metric_name'].startswith('ValueDrift'):
            col = metric['config']['column']
            value = metric['value']
            threshold = metric['config']['threshold']
            status = "⚠️  DRIFTED" if value > threshold else "✅ stable"
            print(f"  {col}: {value:.4f} (threshold: {threshold}) — {status}")

    if drift_detected:
        print("\n🚨 ALERT: Significant data drift detected! Model should be retrained.")
    else:
        print("\n✅ No significant drift detected. Model is stable.")

    return drift_detected


if __name__ == "__main__":
    run_drift_detection()