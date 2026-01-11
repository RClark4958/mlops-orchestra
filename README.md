# MLOps Orchestra

An intelligent multi-agent orchestration framework for ML operations on Databricks. Automate your entire ML/LLM lifecycle with specialized AI agents that handle everything from data preparation to production deployment.

**Think of it as a symphony orchestra where each AI agent plays its part to deliver flawless ML operations.**

## Architecture

The system consists of specialized agents coordinated by an orchestrator:

### Agents

1. **Orchestrator**: Coordinates workflows and manages agent communication
2. **DevOps Engineer**: Handles infrastructure, CI/CD pipelines, containerization, and deployments
3. **MLOps Engineer**: Manages ML model lifecycle, training, evaluation, and monitoring
4. **LLMOps Engineer**: Specializes in LLM fine-tuning, RAG systems, and inference optimization

### Core Features

- **Complete ML Lifecycle Management**: Data preparation, training, evaluation, deployment
- **LLM Operations**: Fine-tuning, prompt engineering, RAG setup, quantization
- **Infrastructure Automation**: Databricks cluster management, auto-scaling, cost optimization
- **CI/CD/CT Pipelines**: Automated testing, continuous training, staged deployments
- **Drift Detection**: Data drift, prediction drift, and performance monitoring
- **A/B Testing**: Model comparison and gradual rollout strategies
- **Safety & Compliance**: PII detection, bias monitoring, audit logging

## Installation

```bash
pip install -r requirements.txt
```

## Configuration

1. Copy the config template:
```bash
cp configs/config.yaml.example configs/config.yaml
```

2. Set environment variables:
```bash
export DATABRICKS_TOKEN=your_token
export DATABRICKS_WORKSPACE=your_workspace_url
```

## Usage

### Basic Usage

```python
import asyncio
from main import MLOpsAgentSystem

async def train_model():
    system = MLOpsAgentSystem()
    await system.initialize()

    # Train a new model
    result = await system.execute_workflow("MODEL_TRAINING", {
        "model_name": "customer_churn",
        "data_source": "databricks_table",
        "table_name": "customer_data",
        "algorithm": "xgboost",
        "target": "churned"
    })

    print(f"Training completed: {result}")
    await system.shutdown()

asyncio.run(train_model())
```

### Workflow Examples

#### 1. Model Training Pipeline
```python
training_params = {
    "model_name": "fraud_detection",
    "data_source": "feature_store",
    "features": ["transaction_amount", "merchant_category", "time_of_day"],
    "target": "is_fraud",
    "algorithm": "random_forest",
    "hyperparameters": {
        "n_estimators": 200,
        "max_depth": 10
    }
}

result = await system.execute_workflow("MODEL_TRAINING", training_params)
```

#### 2. LLM Fine-tuning
```python
llm_params = {
    "model_name": "domain_specific_llm",
    "base_model": "llama-2-7b",
    "training_data": "dbfs:/llm_data/training.jsonl",
    "method": "lora",
    "epochs": 3,
    "batch_size": 4,
    "learning_rate": 2e-5
}

result = await system.execute_workflow("LLM_FINE_TUNING", llm_params)
```

#### 3. Model Deployment
```python
deployment_params = {
    "model_name": "recommendation_model",
    "model_version": "3",
    "environment": "production",
    "strategy": "blue_green",
    "canary_percentage": 10,
    "monitoring_enabled": True
}

result = await system.execute_workflow("MODEL_DEPLOYMENT", deployment_params)
```

#### 4. Drift Detection and Retraining
```python
retraining_params = {
    "model_name": "price_prediction",
    "drift_threshold": 0.3,
    "new_data_path": "dbfs:/data/latest",
    "auto_deploy": False,
    "ab_test_duration_days": 7
}

result = await system.execute_workflow("RETRAINING", retraining_params)
```

### Direct Agent Tasks

```python
# Direct MLOps task
result = await system.run_agent_task(
    "MLOpsEngineer",
    "evaluate_model",
    {"model_name": "my_model", "test_data": "dbfs:/test_data"}
)

# Direct DevOps task
result = await system.run_agent_task(
    "DevOpsEngineer",
    "setup_monitoring",
    {"model_name": "production_model", "alert_channels": ["slack", "email"]}
)
```

## Workflows

### Predefined Workflows

1. **MODEL_TRAINING**: End-to-end model training pipeline
2. **LLM_FINE_TUNING**: LLM fine-tuning and optimization
3. **MODEL_DEPLOYMENT**: Staged deployment with validation
4. **RETRAINING**: Automated retraining on drift detection

### Custom Workflows

Create custom workflows by modifying the orchestrator's workflow templates:

```python
custom_workflow = {
    "steps": [
        {"agent": "MLOpsEngineer", "task": "validate_data", "dependencies": []},
        {"agent": "LLMOpsEngineer", "task": "generate_embeddings", "dependencies": ["validate_data"]},
        {"agent": "DevOpsEngineer", "task": "deploy_vector_db", "dependencies": ["generate_embeddings"]}
    ]
}
```

## Monitoring

The system provides comprehensive monitoring through:

- Real-time metrics dashboard
- Drift detection alerts
- Performance degradation tracking
- Resource utilization monitoring
- Cost tracking and optimization

Access dashboards at: `https://monitoring.databricks.com/mlops/`

## API Reference

### MLOpsAgentSystem

- `initialize()`: Initialize the agent system
- `execute_workflow(workflow_type, parameters)`: Execute a predefined workflow
- `run_agent_task(agent_name, task_name, parameters)`: Run a specific agent task
- `get_system_status()`: Get current system status
- `shutdown()`: Gracefully shutdown the system

### Agent Tasks

#### DevOps Engineer
- `setup_infrastructure`: Provision Databricks infrastructure
- `containerize_model`: Create Docker containers for models
- `setup_ci_cd`: Configure CI/CD pipelines
- `deploy_to_staging/production`: Deploy models to environments

#### MLOps Engineer
- `prepare_data`: Data preparation and validation
- `train_model`: Model training with experiment tracking
- `evaluate_model`: Model evaluation and metrics
- `detect_drift`: Drift detection and monitoring

#### LLMOps Engineer
- `fine_tune_model`: LLM fine-tuning with LoRA/QLoRA
- `setup_rag`: Configure RAG systems
- `optimize_prompts`: Prompt optimization
- `quantize_model`: Model quantization for efficiency

## Best Practices

1. **Version Control**: Track all model versions in MLflow
2. **Monitoring**: Enable comprehensive monitoring for production models
3. **Testing**: Implement thorough testing before production deployment
4. **Documentation**: Document model assumptions and limitations
5. **Security**: Use secret scopes for sensitive credentials

## Contributing

Please see CONTRIBUTING.md for guidelines on contributing to this project.

## License

This project is licensed under the MIT License - see LICENSE file for details.