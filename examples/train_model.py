import asyncio
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import MLOpsAgentSystem


async def train_fraud_detection_model():
    """Example: Train a fraud detection model using the MLOps Agent System"""

    system = MLOpsAgentSystem()
    await system.initialize()

    print("Starting fraud detection model training workflow...")

    training_params = {
        "model_name": "fraud_detection_v2",
        "data_source": "databricks_table",
        "table_name": "transactions_table",
        "features": [
            "transaction_amount",
            "merchant_category",
            "time_of_day",
            "user_location",
            "transaction_frequency",
            "account_age_days"
        ],
        "target": "is_fraud",
        "algorithm": "xgboost",
        "hyperparameters": {
            "n_estimators": 200,
            "max_depth": 8,
            "learning_rate": 0.1,
            "subsample": 0.8,
            "colsample_bytree": 0.8
        },
        "split_ratio": {
            "train": 0.7,
            "val": 0.15,
            "test": 0.15
        },
        "experiment_name": "fraud_detection_experiments"
    }

    result = await system.execute_workflow("MODEL_TRAINING", training_params)

    print(f"\nWorkflow Status: {result['status']}")
    print(f"Workflow ID: {result.get('workflow_id')}")

    if result['status'] == 'completed':
        print("\nWorkflow Results:")
        for step, step_result in result.get('results', {}).items():
            print(f"  {step}: {step_result.get('status', 'N/A')}")

    await system.shutdown()


async def train_with_monitoring():
    """Example: Train a model with monitoring and drift detection setup"""

    system = MLOpsAgentSystem()
    await system.initialize()

    print("Training model with monitoring setup...")

    prepare_data = await system.run_agent_task(
        "MLOpsEngineer",
        "prepare_data",
        {
            "data_source": "feature_store",
            "table_name": "customer_features",
            "target": "churn",
            "missing_strategy": "median"
        }
    )
    print(f"Data preparation: {prepare_data['status']}")

    train_model = await system.run_agent_task(
        "MLOpsEngineer",
        "train_model",
        {
            "model_name": "customer_churn_predictor",
            "algorithm": "random_forest",
            "hyperparameters": {
                "n_estimators": 100,
                "max_depth": 10,
                "min_samples_split": 5
            }
        }
    )
    print(f"Model training: {train_model['status']}")

    evaluate = await system.run_agent_task(
        "MLOpsEngineer",
        "evaluate_model",
        {
            "model_name": "customer_churn_predictor",
            "model_type": "classification"
        }
    )
    print(f"Model evaluation: {evaluate['status']}")
    print(f"Metrics: {evaluate.get('metrics', {})}")

    monitoring = await system.run_agent_task(
        "MLOpsEngineer",
        "setup_monitoring",
        {
            "model_name": "customer_churn_predictor",
            "metrics_to_track": ["accuracy", "precision", "recall", "f1_score"],
            "alert_channels": ["email", "slack"]
        }
    )
    print(f"Monitoring setup: {monitoring['status']}")

    await system.shutdown()


async def retrain_on_drift():
    """Example: Detect drift and trigger retraining"""

    system = MLOpsAgentSystem()
    await system.initialize()

    print("Checking for model drift...")

    drift_check = await system.run_agent_task(
        "MLOpsEngineer",
        "detect_drift",
        {
            "model_name": "recommendation_model",
            "data_path": "dbfs:/data/latest_interactions"
        }
    )

    print(f"Drift detection: {drift_check['status']}")
    print(f"Drift detected: {drift_check['analysis']['data_drift']['detected']}")

    if drift_check['analysis']['data_drift']['detected']:
        print("\nDrift detected! Triggering retraining workflow...")

        retraining_params = {
            "model_name": "recommendation_model",
            "base_model": "recommendation_model_v1",
            "new_data_path": "dbfs:/data/latest_interactions",
            "strategy": "incremental",
            "hyperparameter_tuning": True
        }

        result = await system.execute_workflow("RETRAINING", retraining_params)
        print(f"Retraining status: {result['status']}")

    await system.shutdown()


if __name__ == "__main__":
    print("MLOps Agent System - Model Training Examples\n")
    print("1. Train fraud detection model")
    print("2. Train with monitoring setup")
    print("3. Detect drift and retrain")

    choice = input("\nSelect example (1-3): ")

    if choice == "1":
        asyncio.run(train_fraud_detection_model())
    elif choice == "2":
        asyncio.run(train_with_monitoring())
    elif choice == "3":
        asyncio.run(retrain_on_drift())
    else:
        print("Invalid choice")