from typing import Dict, Any, List, Optional
import asyncio
from datetime import datetime
from core.interfaces import MLFlowInterface


class MLFlowClient(MLFlowInterface):
    def __init__(self, tracking_uri: str):
        self.tracking_uri = tracking_uri
        self.experiments = {}
        self.models = {}
        self.runs = {}

    async def create_experiment(self, name: str, tags: Dict[str, str]) -> str:
        experiment_id = f"exp-{datetime.now().strftime('%Y%m%d%H%M%S')}"
        self.experiments[experiment_id] = {
            "name": name,
            "tags": tags,
            "created_at": datetime.now().isoformat(),
            "lifecycle_stage": "active"
        }
        return experiment_id

    async def log_metrics(self, run_id: str, metrics: Dict[str, float]) -> bool:
        if run_id not in self.runs:
            self.runs[run_id] = {"metrics": {}, "params": {}, "tags": {}}

        self.runs[run_id]["metrics"].update(metrics)
        return True

    async def log_model(self, run_id: str, model: Any, artifact_path: str) -> str:
        model_uri = f"runs:/{run_id}/{artifact_path}"

        if run_id not in self.runs:
            self.runs[run_id] = {"metrics": {}, "params": {}, "tags": {}}

        self.runs[run_id]["model"] = {
            "artifact_path": artifact_path,
            "model_uri": model_uri,
            "logged_at": datetime.now().isoformat()
        }

        return model_uri

    async def register_model(self, model_uri: str, model_name: str) -> Dict[str, Any]:
        version = len(self.models.get(model_name, [])) + 1

        model_version = {
            "name": model_name,
            "version": str(version),
            "source": model_uri,
            "creation_timestamp": datetime.now().isoformat(),
            "current_stage": "None",
            "description": f"Model version {version} for {model_name}"
        }

        if model_name not in self.models:
            self.models[model_name] = []
        self.models[model_name].append(model_version)

        return model_version

    async def transition_model_stage(self, model_name: str, version: str, stage: str) -> bool:
        if model_name in self.models:
            for model_version in self.models[model_name]:
                if model_version["version"] == version:
                    model_version["current_stage"] = stage
                    model_version["last_updated"] = datetime.now().isoformat()
                    return True
        return False

    async def get_model_version(self, model_name: str, version: str) -> Dict[str, Any]:
        if model_name in self.models:
            for model_version in self.models[model_name]:
                if model_version["version"] == version:
                    return model_version
        return {}

    async def compare_models(self, model_versions: List[str]) -> Dict[str, Any]:
        comparison = {
            "models": [],
            "metrics_comparison": {},
            "best_model": None,
            "comparison_timestamp": datetime.now().isoformat()
        }

        for model_version in model_versions:
            model_name, version = model_version.rsplit("/", 1)
            model_data = await self.get_model_version(model_name, version)

            comparison["models"].append({
                "model": model_version,
                "stage": model_data.get("current_stage", "None"),
                "metrics": {
                    "accuracy": 0.85 + (int(version) * 0.02),
                    "f1_score": 0.82 + (int(version) * 0.02),
                    "loss": 0.25 - (int(version) * 0.01)
                }
            })

        if comparison["models"]:
            comparison["best_model"] = max(
                comparison["models"],
                key=lambda x: x["metrics"]["accuracy"]
            )["model"]

        return comparison

    async def start_run(self, experiment_id: str, run_name: Optional[str] = None) -> str:
        run_id = f"run-{datetime.now().strftime('%Y%m%d%H%M%S')}"
        self.runs[run_id] = {
            "experiment_id": experiment_id,
            "run_name": run_name or run_id,
            "status": "RUNNING",
            "start_time": datetime.now().isoformat(),
            "metrics": {},
            "params": {},
            "tags": {}
        }
        return run_id

    async def end_run(self, run_id: str, status: str = "FINISHED") -> bool:
        if run_id in self.runs:
            self.runs[run_id]["status"] = status
            self.runs[run_id]["end_time"] = datetime.now().isoformat()
            return True
        return False

    async def log_params(self, run_id: str, params: Dict[str, Any]) -> bool:
        if run_id not in self.runs:
            self.runs[run_id] = {"metrics": {}, "params": {}, "tags": {}}

        self.runs[run_id]["params"].update(params)
        return True

    async def log_tags(self, run_id: str, tags: Dict[str, str]) -> bool:
        if run_id not in self.runs:
            self.runs[run_id] = {"metrics": {}, "params": {}, "tags": {}}

        self.runs[run_id]["tags"].update(tags)
        return True

    async def search_runs(self, experiment_ids: List[str], filter_string: Optional[str] = None) -> List[Dict[str, Any]]:
        filtered_runs = []

        for run_id, run_data in self.runs.items():
            if run_data.get("experiment_id") in experiment_ids:
                filtered_runs.append({
                    "run_id": run_id,
                    "experiment_id": run_data["experiment_id"],
                    "status": run_data.get("status", "RUNNING"),
                    "metrics": run_data.get("metrics", {}),
                    "params": run_data.get("params", {}),
                    "tags": run_data.get("tags", {})
                })

        return filtered_runs

    async def get_metric_history(self, run_id: str, metric_key: str) -> List[Dict[str, Any]]:
        history = []

        if run_id in self.runs and metric_key in self.runs[run_id].get("metrics", {}):
            value = self.runs[run_id]["metrics"][metric_key]
            history.append({
                "timestamp": datetime.now().isoformat(),
                "step": 0,
                "value": value
            })

        return history

    async def download_artifacts(self, run_id: str, path: str) -> str:
        local_path = f"/tmp/mlflow/{run_id}/{path}"
        return local_path

    async def list_artifacts(self, run_id: str, path: Optional[str] = None) -> List[Dict[str, Any]]:
        artifacts = [
            {"path": "model", "is_dir": True, "file_size": None},
            {"path": "model/model.pkl", "is_dir": False, "file_size": 125000000},
            {"path": "model/requirements.txt", "is_dir": False, "file_size": 1024},
            {"path": "metrics.json", "is_dir": False, "file_size": 2048}
        ]
        return artifacts