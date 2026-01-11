import asyncio
import yaml
import os
from typing import Dict, Any
from core import Orchestrator
from agents import DevOpsEngineer, MLOpsEngineer, LLMOpsEngineer
from utils import DatabricksClient, MLFlowClient, MonitoringService, setup_logging


class MLOpsAgentSystem:
    def __init__(self, config_path: str = "configs/config.yaml"):
        self.config = self._load_config(config_path)
        self.logger = setup_logging(
            level=self.config["logging"]["level"],
            log_file=self.config["logging"].get("file_path")
        )
        self.orchestrator = None
        self.agents = {}
        self.clients = {}

    def _load_config(self, config_path: str) -> Dict[str, Any]:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)

        for key, value in config.items():
            if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
                env_var = value[2:-1]
                config[key] = os.environ.get(env_var, value)

        return config

    async def initialize(self):
        self.logger.info("Initializing MLOps Agent System")

        self.clients["databricks"] = DatabricksClient(
            workspace_url=self.config["databricks"]["workspace_url"],
            token=self.config["databricks"]["token"]
        )

        self.clients["mlflow"] = MLFlowClient(
            tracking_uri=self.config["mlflow"]["tracking_uri"]
        )

        self.clients["monitoring"] = MonitoringService()

        self.orchestrator = Orchestrator()

        if self.config["agents"]["devops_engineer"]["enabled"]:
            self.agents["DevOpsEngineer"] = DevOpsEngineer()

        if self.config["agents"]["mlops_engineer"]["enabled"]:
            self.agents["MLOpsEngineer"] = MLOpsEngineer()

        if self.config["agents"]["llmops_engineer"]["enabled"]:
            self.agents["LLMOpsEngineer"] = LLMOpsEngineer()

        for agent in self.agents.values():
            self.orchestrator.register_agent(agent)

        self.logger.info(f"Initialized {len(self.agents)} agents")

    async def execute_workflow(self, workflow_type: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info(f"Executing workflow: {workflow_type}")

        task = {
            "workflow_type": workflow_type,
            "parameters": parameters
        }

        result = await self.orchestrator.process_task(task)

        self.logger.info(f"Workflow {workflow_type} completed with status: {result.get('status')}")
        return result

    async def run_agent_task(self, agent_name: str, task_name: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
        if agent_name not in self.agents:
            return {"error": f"Agent {agent_name} not found"}

        agent = self.agents[agent_name]
        task = {
            "task_name": task_name,
            "parameters": parameters
        }

        result = await agent.process_task(task)
        return result

    async def get_system_status(self) -> Dict[str, Any]:
        status = {
            "orchestrator": {
                "active_workflows": len(self.orchestrator.workflows),
                "registered_agents": len(self.orchestrator.agent_registry)
            },
            "agents": await self.orchestrator.get_agent_status(),
            "config_version": self.config["version"]
        }
        return status

    async def shutdown(self):
        self.logger.info("Shutting down MLOps Agent System")


async def main():
    system = MLOpsAgentSystem()
    await system.initialize()

    print("\n=== MLOps Agent System Initialized ===\n")
    print("Available Workflows:")
    print("1. MODEL_TRAINING - Complete ML model training pipeline")
    print("2. LLM_FINE_TUNING - Fine-tune and deploy LLM")
    print("3. MODEL_DEPLOYMENT - Deploy model to production")
    print("4. RETRAINING - Retrain model on drift detection")
    print("\nExample Usage:\n")

    example_training = {
        "model_name": "fraud_detection_model",
        "data_source": "databricks_table",
        "table_name": "transactions",
        "algorithm": "xgboost",
        "target": "is_fraud"
    }

    print("Training a new model:")
    result = await system.execute_workflow("MODEL_TRAINING", example_training)
    print(f"Result: {result['status']}")

    example_llm = {
        "model_name": "custom_llm",
        "base_model": "llama-2-7b",
        "data_source": "custom_dataset",
        "num_samples": 10000,
        "epochs": 3
    }

    print("\nFine-tuning an LLM:")
    result = await system.execute_workflow("LLM_FINE_TUNING", example_llm)
    print(f"Result: {result['status']}")

    status = await system.get_system_status()
    print(f"\nSystem Status: {status}")

    await system.shutdown()


if __name__ == "__main__":
    asyncio.run(main())