from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional
from datetime import datetime
import asyncio


class DatabricksInterface(ABC):
    @abstractmethod
    async def create_cluster(self, config: Dict[str, Any]) -> str:
        pass

    @abstractmethod
    async def submit_job(self, job_config: Dict[str, Any]) -> str:
        pass

    @abstractmethod
    async def get_job_status(self, job_id: str) -> Dict[str, Any]:
        pass

    @abstractmethod
    async def create_notebook(self, path: str, content: str, language: str = "python") -> bool:
        pass

    @abstractmethod
    async def execute_notebook(self, path: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
        pass

    @abstractmethod
    async def register_model(self, model_name: str, model_path: str) -> str:
        pass

    @abstractmethod
    async def create_feature_store(self, name: str, schema: Dict[str, Any]) -> str:
        pass

    @abstractmethod
    async def update_feature_store(self, name: str, data_path: str) -> bool:
        pass


class MLFlowInterface(ABC):
    @abstractmethod
    async def create_experiment(self, name: str, tags: Dict[str, str]) -> str:
        pass

    @abstractmethod
    async def log_metrics(self, run_id: str, metrics: Dict[str, float]) -> bool:
        pass

    @abstractmethod
    async def log_model(self, run_id: str, model: Any, artifact_path: str) -> str:
        pass

    @abstractmethod
    async def register_model(self, model_uri: str, model_name: str) -> Dict[str, Any]:
        pass

    @abstractmethod
    async def transition_model_stage(self, model_name: str, version: str, stage: str) -> bool:
        pass

    @abstractmethod
    async def get_model_version(self, model_name: str, version: str) -> Dict[str, Any]:
        pass

    @abstractmethod
    async def compare_models(self, model_versions: List[str]) -> Dict[str, Any]:
        pass


class GitInterface(ABC):
    @abstractmethod
    async def clone_repo(self, repo_url: str, branch: str = "main") -> str:
        pass

    @abstractmethod
    async def create_branch(self, branch_name: str) -> bool:
        pass

    @abstractmethod
    async def commit_changes(self, message: str, files: List[str]) -> str:
        pass

    @abstractmethod
    async def push_changes(self, branch: str) -> bool:
        pass

    @abstractmethod
    async def create_pull_request(self, title: str, description: str, source_branch: str, target_branch: str) -> str:
        pass

    @abstractmethod
    async def merge_pull_request(self, pr_id: str) -> bool:
        pass

    @abstractmethod
    async def tag_release(self, tag: str, message: str) -> str:
        pass


class MonitoringInterface(ABC):
    @abstractmethod
    async def check_data_drift(self, model_name: str, data_path: str) -> Dict[str, Any]:
        pass

    @abstractmethod
    async def check_model_performance(self, model_name: str, metrics: Dict[str, float]) -> Dict[str, Any]:
        pass

    @abstractmethod
    async def check_prediction_drift(self, model_name: str, predictions: List[Any]) -> Dict[str, Any]:
        pass

    @abstractmethod
    async def send_alert(self, alert_type: str, message: str, severity: str) -> bool:
        pass

    @abstractmethod
    async def log_monitoring_metrics(self, metrics: Dict[str, Any]) -> bool:
        pass

    @abstractmethod
    async def get_monitoring_dashboard(self, model_name: str, time_range: str) -> Dict[str, Any]:
        pass