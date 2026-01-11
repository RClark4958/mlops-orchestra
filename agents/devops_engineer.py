from typing import Dict, Any, List, Optional, Tuple
from core.base_agent import BaseAgent, AgentState
import asyncio
import json
import logging
from datetime import datetime


class DevOpsEngineer(BaseAgent):
    def __init__(self):
        super().__init__(
            name="DevOpsEngineer",
            role="Infrastructure, CI/CD, and Deployment Management",
            capabilities=[
                "infrastructure_provisioning",
                "ci_cd_pipeline_setup",
                "containerization",
                "kubernetes_deployment",
                "databricks_cluster_management",
                "monitoring_setup",
                "security_configuration",
                "artifact_management",
                "rollback_management",
                "performance_optimization"
            ]
        )
        self.databricks_client = None
        self.k8s_client = None
        self.docker_client = None
        self.terraform_state = {}

    async def process_task(self, task: Dict[str, Any]) -> Dict[str, Any]:
        task_name = task.get("task_name", "")
        parameters = task.get("parameters", {})

        self.logger.info(f"Processing task: {task_name}")

        task_handlers = {
            "setup_infrastructure": self._setup_infrastructure,
            "containerize_model": self._containerize_model,
            "setup_ci_cd": self._setup_ci_cd_pipeline,
            "deploy_to_staging": self._deploy_to_staging,
            "deploy_to_production": self._deploy_to_production,
            "create_deployment_pipeline": self._create_deployment_pipeline,
            "setup_databricks_cluster": self._setup_databricks_cluster,
            "configure_monitoring": self._configure_monitoring,
            "rollback_deployment": self._rollback_deployment,
            "scale_infrastructure": self._scale_infrastructure,
            "deploy_llm_endpoint": self._deploy_llm_endpoint,
            "stage_new_model": self._stage_new_model,
            "promote_model": self._promote_model
        }

        handler = task_handlers.get(task_name)
        if handler:
            return await handler(parameters)
        else:
            return {"error": f"Unknown task: {task_name}"}

    async def validate_task(self, task: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        required_fields = ["task_name"]
        for field in required_fields:
            if field not in task:
                return False, f"Missing required field: {field}"

        task_name = task.get("task_name")
        valid_tasks = [
            "setup_infrastructure", "containerize_model", "setup_ci_cd",
            "deploy_to_staging", "deploy_to_production", "create_deployment_pipeline",
            "setup_databricks_cluster", "configure_monitoring", "rollback_deployment",
            "scale_infrastructure", "deploy_llm_endpoint", "stage_new_model", "promote_model"
        ]

        if task_name not in valid_tasks:
            return False, f"Invalid task: {task_name}"

        return True, None

    async def _setup_infrastructure(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Setting up infrastructure")

        infra_config = {
            "databricks_workspace": parameters.get("workspace_name", "mlops-workspace"),
            "cluster_config": {
                "cluster_name": parameters.get("cluster_name", "mlops-cluster"),
                "spark_version": "11.3.x-ml-scala2.12",
                "node_type_id": parameters.get("node_type", "i3.xlarge"),
                "num_workers": parameters.get("num_workers", 2),
                "autoscaling": {
                    "min_workers": 1,
                    "max_workers": parameters.get("max_workers", 8)
                }
            },
            "storage": {
                "type": "dbfs",
                "paths": {
                    "models": "/databricks/models",
                    "data": "/databricks/data",
                    "logs": "/databricks/logs",
                    "artifacts": "/databricks/artifacts"
                }
            },
            "networking": {
                "vpc_id": parameters.get("vpc_id"),
                "subnet_ids": parameters.get("subnet_ids", []),
                "security_groups": ["sg-mlops"]
            }
        }

        terraform_template = self._generate_terraform_template(infra_config)

        result = {
            "status": "infrastructure_configured",
            "config": infra_config,
            "terraform_template": terraform_template,
            "estimated_cost": self._estimate_infrastructure_cost(infra_config)
        }

        self.terraform_state = infra_config
        return result

    async def _containerize_model(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Containerizing model")

        model_path = parameters.get("model_path")
        model_type = parameters.get("model_type", "sklearn")

        dockerfile_content = self._generate_dockerfile(model_type, parameters)

        container_config = {
            "image_name": f"mlops/{parameters.get('model_name', 'model')}",
            "image_tag": parameters.get("version", "latest"),
            "base_image": self._get_base_image(model_type),
            "dockerfile": dockerfile_content,
            "requirements": self._generate_requirements(model_type, parameters),
            "entry_point": "serve.py"
        }

        serving_script = self._generate_serving_script(model_type, parameters)

        return {
            "status": "containerized",
            "container_config": container_config,
            "dockerfile": dockerfile_content,
            "serving_script": serving_script,
            "registry_url": f"databricks.azurecr.io/{container_config['image_name']}:{container_config['image_tag']}"
        }

    async def _setup_ci_cd_pipeline(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Setting up CI/CD pipeline")

        pipeline_config = {
            "type": "github_actions",
            "stages": [
                {
                    "name": "test",
                    "steps": [
                        "checkout",
                        "setup_python",
                        "install_dependencies",
                        "run_tests",
                        "code_quality_check"
                    ]
                },
                {
                    "name": "build",
                    "steps": [
                        "build_model",
                        "validate_model",
                        "create_artifacts"
                    ]
                },
                {
                    "name": "containerize",
                    "steps": [
                        "build_docker_image",
                        "scan_image",
                        "push_to_registry"
                    ]
                },
                {
                    "name": "deploy_staging",
                    "steps": [
                        "deploy_to_databricks_staging",
                        "run_integration_tests",
                        "performance_tests"
                    ]
                },
                {
                    "name": "deploy_production",
                    "steps": [
                        "approval_gate",
                        "deploy_to_databricks_prod",
                        "smoke_tests",
                        "monitoring_setup"
                    ]
                }
            ]
        }

        github_workflow = self._generate_github_workflow(pipeline_config, parameters)
        databricks_job_config = self._generate_databricks_job_config(parameters)

        return {
            "status": "ci_cd_configured",
            "pipeline_config": pipeline_config,
            "github_workflow": github_workflow,
            "databricks_job": databricks_job_config,
            "webhook_url": f"https://api.github.com/repos/{parameters.get('repo')}/actions"
        }

    async def _deploy_to_staging(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Deploying to staging environment")

        deployment_config = {
            "environment": "staging",
            "cluster_id": parameters.get("staging_cluster_id"),
            "model_uri": parameters.get("model_uri"),
            "endpoint_name": f"{parameters.get('model_name')}-staging",
            "resources": {
                "cpu": "2",
                "memory": "4Gi",
                "gpu": parameters.get("gpu_required", False)
            },
            "scaling": {
                "min_replicas": 1,
                "max_replicas": 3,
                "target_cpu_utilization": 70
            }
        }

        deployment_result = {
            "status": "deployed_to_staging",
            "endpoint_url": f"https://staging.databricks.com/serving/{deployment_config['endpoint_name']}",
            "deployment_id": f"dep-{datetime.now().strftime('%Y%m%d%H%M%S')}",
            "config": deployment_config,
            "health_check_url": f"https://staging.databricks.com/serving/{deployment_config['endpoint_name']}/health"
        }

        return deployment_result

    async def _deploy_to_production(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Deploying to production environment")

        deployment_config = {
            "environment": "production",
            "cluster_id": parameters.get("prod_cluster_id"),
            "model_uri": parameters.get("model_uri"),
            "endpoint_name": parameters.get("model_name"),
            "resources": {
                "cpu": "4",
                "memory": "8Gi",
                "gpu": parameters.get("gpu_required", False)
            },
            "scaling": {
                "min_replicas": 2,
                "max_replicas": 10,
                "target_cpu_utilization": 60
            },
            "deployment_strategy": parameters.get("strategy", "blue_green"),
            "canary_percentage": parameters.get("canary_percentage", 10)
        }

        deployment_result = {
            "status": "deployed_to_production",
            "endpoint_url": f"https://api.databricks.com/serving/{deployment_config['endpoint_name']}",
            "deployment_id": f"prod-{datetime.now().strftime('%Y%m%d%H%M%S')}",
            "config": deployment_config,
            "monitoring_dashboard": f"https://monitoring.databricks.com/dashboard/{deployment_config['endpoint_name']}",
            "rollback_plan": self._generate_rollback_plan(parameters)
        }

        return deployment_result

    async def _deploy_llm_endpoint(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Deploying LLM endpoint")

        llm_config = {
            "model_name": parameters.get("model_name"),
            "model_size": parameters.get("model_size"),
            "endpoint_type": "gpu_optimized",
            "gpu_type": parameters.get("gpu_type", "A100"),
            "num_gpus": parameters.get("num_gpus", 2),
            "batch_size": parameters.get("batch_size", 32),
            "max_tokens": parameters.get("max_tokens", 2048),
            "temperature": parameters.get("temperature", 0.7),
            "serving_framework": "vllm",
            "quantization": parameters.get("quantization", "int8")
        }

        deployment = {
            "status": "llm_deployed",
            "endpoint_url": f"https://llm.databricks.com/v1/models/{llm_config['model_name']}",
            "streaming_url": f"wss://llm.databricks.com/v1/models/{llm_config['model_name']}/stream",
            "config": llm_config,
            "performance_metrics": {
                "expected_latency_ms": 100,
                "throughput_tokens_per_sec": 1000,
                "cost_per_1k_tokens": 0.002
            }
        }

        return deployment

    def _generate_terraform_template(self, config: Dict[str, Any]) -> str:
        template = f"""
terraform {{
  required_providers {{
    databricks = {{
      source = "databricks/databricks"
    }}
  }}
}}

resource "databricks_cluster" "mlops_cluster" {{
  cluster_name = "{config['cluster_config']['cluster_name']}"
  spark_version = "{config['cluster_config']['spark_version']}"
  node_type_id = "{config['cluster_config']['node_type_id']}"

  autoscale {{
    min_workers = {config['cluster_config']['autoscaling']['min_workers']}
    max_workers = {config['cluster_config']['autoscaling']['max_workers']}
  }}
}}

resource "databricks_dbfs_file" "model_storage" {{
  path = "{config['storage']['paths']['models']}"
}}
"""
        return template

    def _generate_dockerfile(self, model_type: str, parameters: Dict[str, Any]) -> str:
        base_images = {
            "sklearn": "python:3.9-slim",
            "tensorflow": "tensorflow/tensorflow:latest-gpu",
            "pytorch": "pytorch/pytorch:latest",
            "llm": "nvidia/cuda:11.8.0-runtime-ubuntu22.04"
        }

        dockerfile = f"""
FROM {base_images.get(model_type, 'python:3.9-slim')}

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY model/ ./model/
COPY serve.py .

EXPOSE 8080

CMD ["python", "serve.py"]
"""
        return dockerfile

    def _generate_github_workflow(self, pipeline_config: Dict[str, Any], parameters: Dict[str, Any]) -> str:
        workflow = """
name: MLOps CI/CD Pipeline

on:
  push:
    branches: [main, develop]
  pull_request:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - name: Set up Python
        uses: actions/setup-python@v2
        with:
          python-version: '3.9'
      - name: Install dependencies
        run: |
          pip install -r requirements.txt
          pip install pytest flake8
      - name: Run tests
        run: pytest tests/
      - name: Lint
        run: flake8 .

  build-and-deploy:
    needs: test
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v2
      - name: Configure Databricks CLI
        run: |
          pip install databricks-cli
          databricks configure --token
      - name: Build and Push Model
        run: |
          python scripts/build_model.py
          databricks fs cp model.pkl dbfs:/models/
      - name: Deploy to Databricks
        run: |
          databricks jobs create --json-file deployment/job_config.json
          databricks jobs run-now --job-id $JOB_ID
"""
        return workflow

    def _generate_databricks_job_config(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "name": f"MLOps-Pipeline-{parameters.get('model_name', 'model')}",
            "tasks": [
                {
                    "task_key": "train_model",
                    "notebook_task": {
                        "notebook_path": "/Workspace/mlops/train",
                        "base_parameters": parameters
                    },
                    "new_cluster": {
                        "spark_version": "11.3.x-ml-scala2.12",
                        "node_type_id": "i3.xlarge",
                        "num_workers": 2
                    }
                }
            ],
            "schedule": {
                "quartz_cron_expression": "0 0 0 * * ?",
                "timezone_id": "UTC"
            }
        }

    def _get_base_image(self, model_type: str) -> str:
        base_images = {
            "sklearn": "python:3.9-slim",
            "tensorflow": "tensorflow/tensorflow:latest",
            "pytorch": "pytorch/pytorch:latest",
            "xgboost": "python:3.9-slim",
            "llm": "nvidia/cuda:11.8.0-runtime-ubuntu22.04"
        }
        return base_images.get(model_type, "python:3.9-slim")

    def _generate_requirements(self, model_type: str, parameters: Dict[str, Any]) -> List[str]:
        base_requirements = [
            "numpy",
            "pandas",
            "scikit-learn",
            "mlflow",
            "databricks-ml-runtime",
            "flask",
            "gunicorn"
        ]

        model_specific = {
            "tensorflow": ["tensorflow>=2.0"],
            "pytorch": ["torch", "torchvision"],
            "xgboost": ["xgboost"],
            "llm": ["transformers", "accelerate", "bitsandbytes"]
        }

        requirements = base_requirements + model_specific.get(model_type, [])
        return requirements

    def _generate_serving_script(self, model_type: str, parameters: Dict[str, Any]) -> str:
        return """
import mlflow
import pandas as pd
from flask import Flask, request, jsonify
import os

app = Flask(__name__)

model = mlflow.pyfunc.load_model(os.environ.get('MODEL_URI'))

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = pd.DataFrame(request.json)
        predictions = model.predict(data)
        return jsonify({'predictions': predictions.tolist()})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy'})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080)
"""

    def _estimate_infrastructure_cost(self, config: Dict[str, Any]) -> Dict[str, Any]:
        hourly_costs = {
            "i3.xlarge": 0.312,
            "i3.2xlarge": 0.624,
            "i3.4xlarge": 1.248
        }

        node_type = config["cluster_config"]["node_type_id"]
        avg_workers = (config["cluster_config"]["autoscaling"]["min_workers"] +
                      config["cluster_config"]["autoscaling"]["max_workers"]) / 2

        hourly_cost = hourly_costs.get(node_type, 0.5) * (avg_workers + 1)

        return {
            "hourly_cost": hourly_cost,
            "daily_cost": hourly_cost * 24,
            "monthly_cost": hourly_cost * 24 * 30
        }

    def _generate_rollback_plan(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "strategy": "automatic",
            "triggers": [
                "error_rate > 5%",
                "latency_p99 > 1000ms",
                "availability < 99.9%"
            ],
            "steps": [
                "pause_traffic",
                "restore_previous_version",
                "validate_rollback",
                "resume_traffic"
            ],
            "notification_channels": ["slack", "email", "pagerduty"]
        }

    async def _create_deployment_pipeline(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "status": "pipeline_created",
            "pipeline_id": f"pipe-{datetime.now().strftime('%Y%m%d%H%M%S')}",
            "stages": ["build", "test", "deploy"],
            "triggers": ["push", "manual", "schedule"]
        }

    async def _stage_new_model(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "status": "model_staged",
            "staging_endpoint": f"https://staging.databricks.com/models/{parameters.get('model_name')}",
            "version": parameters.get("version", "latest")
        }

    async def _promote_model(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "status": "model_promoted",
            "production_endpoint": f"https://api.databricks.com/models/{parameters.get('model_name')}",
            "promoted_from": "staging",
            "promoted_at": datetime.now().isoformat()
        }

    async def _configure_monitoring(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "status": "monitoring_configured",
            "dashboards": ["performance", "errors", "usage"],
            "alerts": ["high_latency", "error_rate", "drift_detection"]
        }

    async def _rollback_deployment(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "status": "rolled_back",
            "previous_version": parameters.get("previous_version"),
            "rollback_reason": parameters.get("reason", "manual_trigger")
        }

    async def _scale_infrastructure(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "status": "scaled",
            "new_capacity": parameters.get("capacity"),
            "scaling_type": parameters.get("type", "horizontal")
        }

    async def _setup_databricks_cluster(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "status": "cluster_created",
            "cluster_id": f"cluster-{datetime.now().strftime('%Y%m%d%H%M%S')}",
            "url": f"https://databricks.com/clusters/{parameters.get('cluster_name')}"
        }