from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
import asyncio
import uuid
from enum import Enum
from .base_agent import BaseAgent, AgentMessage, MessageType, AgentState
import logging


class WorkflowState(Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    PAUSED = "paused"


class WorkflowType(Enum):
    MODEL_TRAINING = "model_training"
    MODEL_DEPLOYMENT = "model_deployment"
    LLM_FINE_TUNING = "llm_fine_tuning"
    DATA_PIPELINE = "data_pipeline"
    MONITORING_SETUP = "monitoring_setup"
    RETRAINING = "retraining"
    AB_TESTING = "ab_testing"
    ROLLBACK = "rollback"


class Orchestrator(BaseAgent):
    def __init__(self):
        super().__init__(
            name="Orchestrator",
            role="Workflow Orchestration and Agent Coordination",
            capabilities=[
                "workflow_management",
                "agent_coordination",
                "task_delegation",
                "resource_allocation",
                "pipeline_orchestration",
                "failure_recovery",
                "monitoring_coordination"
            ]
        )
        self.workflows: Dict[str, Dict[str, Any]] = {}
        self.agent_registry: Dict[str, BaseAgent] = {}
        self.task_queue: asyncio.Queue = asyncio.Queue()
        self.workflow_templates = self._initialize_workflow_templates()
        self.logger = logging.getLogger("Orchestrator")

    def _initialize_workflow_templates(self) -> Dict[str, Dict[str, Any]]:
        return {
            WorkflowType.MODEL_TRAINING: {
                "steps": [
                    {"agent": "MLOpsEngineer", "task": "prepare_data", "dependencies": []},
                    {"agent": "MLOpsEngineer", "task": "feature_engineering", "dependencies": ["prepare_data"]},
                    {"agent": "MLOpsEngineer", "task": "train_model", "dependencies": ["feature_engineering"]},
                    {"agent": "MLOpsEngineer", "task": "evaluate_model", "dependencies": ["train_model"]},
                    {"agent": "DevOpsEngineer", "task": "containerize_model", "dependencies": ["evaluate_model"]},
                    {"agent": "DevOpsEngineer", "task": "setup_ci_cd", "dependencies": ["containerize_model"]}
                ]
            },
            WorkflowType.LLM_FINE_TUNING: {
                "steps": [
                    {"agent": "LLMOpsEngineer", "task": "prepare_training_data", "dependencies": []},
                    {"agent": "LLMOpsEngineer", "task": "setup_fine_tuning", "dependencies": ["prepare_training_data"]},
                    {"agent": "LLMOpsEngineer", "task": "fine_tune_model", "dependencies": ["setup_fine_tuning"]},
                    {"agent": "LLMOpsEngineer", "task": "evaluate_llm", "dependencies": ["fine_tune_model"]},
                    {"agent": "LLMOpsEngineer", "task": "setup_inference", "dependencies": ["evaluate_llm"]},
                    {"agent": "DevOpsEngineer", "task": "deploy_llm_endpoint", "dependencies": ["setup_inference"]}
                ]
            },
            WorkflowType.MODEL_DEPLOYMENT: {
                "steps": [
                    {"agent": "DevOpsEngineer", "task": "setup_infrastructure", "dependencies": []},
                    {"agent": "MLOpsEngineer", "task": "register_model", "dependencies": []},
                    {"agent": "DevOpsEngineer", "task": "create_deployment_pipeline", "dependencies": ["setup_infrastructure", "register_model"]},
                    {"agent": "MLOpsEngineer", "task": "setup_monitoring", "dependencies": ["create_deployment_pipeline"]},
                    {"agent": "DevOpsEngineer", "task": "deploy_to_staging", "dependencies": ["setup_monitoring"]},
                    {"agent": "MLOpsEngineer", "task": "validate_deployment", "dependencies": ["deploy_to_staging"]},
                    {"agent": "DevOpsEngineer", "task": "deploy_to_production", "dependencies": ["validate_deployment"]}
                ]
            },
            WorkflowType.RETRAINING: {
                "steps": [
                    {"agent": "MLOpsEngineer", "task": "detect_drift", "dependencies": []},
                    {"agent": "MLOpsEngineer", "task": "collect_new_data", "dependencies": ["detect_drift"]},
                    {"agent": "MLOpsEngineer", "task": "retrain_model", "dependencies": ["collect_new_data"]},
                    {"agent": "MLOpsEngineer", "task": "compare_models", "dependencies": ["retrain_model"]},
                    {"agent": "DevOpsEngineer", "task": "stage_new_model", "dependencies": ["compare_models"]},
                    {"agent": "MLOpsEngineer", "task": "ab_test", "dependencies": ["stage_new_model"]},
                    {"agent": "DevOpsEngineer", "task": "promote_model", "dependencies": ["ab_test"]}
                ]
            }
        }

    async def process_task(self, task: Dict[str, Any]) -> Dict[str, Any]:
        workflow_type = task.get("workflow_type")
        if workflow_type and workflow_type in WorkflowType.__members__:
            return await self.execute_workflow(WorkflowType[workflow_type], task.get("parameters", {}))
        else:
            return await self.delegate_single_task(task)

    async def validate_task(self, task: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        if not task.get("workflow_type") and not task.get("agent"):
            return False, "Either workflow_type or target agent must be specified"
        return True, None

    async def execute_workflow(self, workflow_type: WorkflowType, parameters: Dict[str, Any]) -> Dict[str, Any]:
        workflow_id = str(uuid.uuid4())
        workflow = {
            "id": workflow_id,
            "type": workflow_type.value,
            "state": WorkflowState.PENDING,
            "parameters": parameters,
            "started_at": datetime.now(),
            "completed_steps": [],
            "current_step": None,
            "results": {}
        }

        self.workflows[workflow_id] = workflow
        self.logger.info(f"Starting workflow {workflow_id} of type {workflow_type.value}")

        try:
            workflow["state"] = WorkflowState.RUNNING
            template = self.workflow_templates.get(workflow_type, {})
            steps = template.get("steps", [])

            for step in steps:
                if not await self._check_dependencies(workflow, step["dependencies"]):
                    raise Exception(f"Dependencies not met for step {step['task']}")

                workflow["current_step"] = step["task"]
                result = await self._execute_step(workflow_id, step, parameters)
                workflow["completed_steps"].append(step["task"])
                workflow["results"][step["task"]] = result

            workflow["state"] = WorkflowState.COMPLETED
            workflow["completed_at"] = datetime.now()
            self.logger.info(f"Workflow {workflow_id} completed successfully")

            return {
                "workflow_id": workflow_id,
                "status": "completed",
                "results": workflow["results"]
            }

        except Exception as e:
            workflow["state"] = WorkflowState.FAILED
            workflow["error"] = str(e)
            self.logger.error(f"Workflow {workflow_id} failed: {e}")
            return {
                "workflow_id": workflow_id,
                "status": "failed",
                "error": str(e)
            }

    async def _check_dependencies(self, workflow: Dict[str, Any], dependencies: List[str]) -> bool:
        completed_steps = workflow.get("completed_steps", [])
        return all(dep in completed_steps for dep in dependencies)

    async def _execute_step(self, workflow_id: str, step: Dict[str, Any], parameters: Dict[str, Any]) -> Dict[str, Any]:
        agent_name = step["agent"]
        task_name = step["task"]

        if agent_name not in self.agent_registry:
            raise Exception(f"Agent {agent_name} not found in registry")

        agent = self.agent_registry[agent_name]
        correlation_id = f"{workflow_id}-{task_name}"

        task_content = {
            "task_name": task_name,
            "workflow_id": workflow_id,
            "parameters": parameters
        }

        await agent.receive_message(AgentMessage(
            sender=self.name,
            recipient=agent_name,
            message_type=MessageType.TASK,
            content=task_content,
            correlation_id=correlation_id
        ))

        timeout = 300
        start_time = asyncio.get_event_loop().time()

        while asyncio.get_event_loop().time() - start_time < timeout:
            try:
                message = await asyncio.wait_for(self.message_queue.get(), timeout=1.0)
                if message.correlation_id == correlation_id:
                    if message.message_type == MessageType.RESULT:
                        return message.content
                    elif message.message_type == MessageType.ERROR:
                        raise Exception(f"Task failed: {message.content.get('error')}")
            except asyncio.TimeoutError:
                continue

        raise Exception(f"Task {task_name} timed out")

    async def delegate_single_task(self, task: Dict[str, Any]) -> Dict[str, Any]:
        agent_name = task.get("agent")
        if agent_name not in self.agent_registry:
            return {"error": f"Agent {agent_name} not found"}

        agent = self.agent_registry[agent_name]
        correlation_id = str(uuid.uuid4())

        await agent.receive_message(AgentMessage(
            sender=self.name,
            recipient=agent_name,
            message_type=MessageType.TASK,
            content=task,
            correlation_id=correlation_id
        ))

        return {"status": "delegated", "correlation_id": correlation_id}

    def register_agent(self, agent: BaseAgent) -> None:
        self.agent_registry[agent.name] = agent
        self.add_collaborator(agent)
        agent.add_collaborator(self)
        self.logger.info(f"Registered agent: {agent.name}")

    async def get_workflow_status(self, workflow_id: str) -> Dict[str, Any]:
        if workflow_id not in self.workflows:
            return {"error": "Workflow not found"}

        workflow = self.workflows[workflow_id]
        return {
            "id": workflow_id,
            "type": workflow["type"],
            "state": workflow["state"].value,
            "current_step": workflow.get("current_step"),
            "completed_steps": workflow.get("completed_steps", []),
            "started_at": workflow["started_at"].isoformat() if workflow.get("started_at") else None,
            "completed_at": workflow.get("completed_at", "").isoformat() if workflow.get("completed_at") else None
        }

    async def pause_workflow(self, workflow_id: str) -> bool:
        if workflow_id in self.workflows:
            self.workflows[workflow_id]["state"] = WorkflowState.PAUSED
            return True
        return False

    async def resume_workflow(self, workflow_id: str) -> bool:
        if workflow_id in self.workflows and self.workflows[workflow_id]["state"] == WorkflowState.PAUSED:
            self.workflows[workflow_id]["state"] = WorkflowState.RUNNING
            return True
        return False

    async def get_agent_status(self) -> Dict[str, Any]:
        status = {}
        for agent_name, agent in self.agent_registry.items():
            status[agent_name] = {
                "state": agent.get_state().value,
                "capabilities": agent.get_capabilities()
            }
        return status