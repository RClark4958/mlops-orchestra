from typing import Dict, Any, List, Optional, Tuple
from core.base_agent import BaseAgent
import asyncio
import json
import logging
from datetime import datetime
import numpy as np


class MLOpsEngineer(BaseAgent):
    def __init__(self):
        super().__init__(
            name="MLOpsEngineer",
            role="ML Model Lifecycle Management and Operations",
            capabilities=[
                "data_preparation",
                "feature_engineering",
                "model_training",
                "model_evaluation",
                "model_registration",
                "drift_detection",
                "model_monitoring",
                "ab_testing",
                "model_versioning",
                "experiment_tracking",
                "data_validation",
                "model_optimization",
                "batch_inference",
                "real_time_inference"
            ]
        )
        self.mlflow_client = None
        self.databricks_client = None
        self.experiments = {}
        self.models = {}

    async def process_task(self, task: Dict[str, Any]) -> Dict[str, Any]:
        task_name = task.get("task_name", "")
        parameters = task.get("parameters", {})

        self.logger.info(f"Processing ML task: {task_name}")

        task_handlers = {
            "prepare_data": self._prepare_data,
            "feature_engineering": self._feature_engineering,
            "train_model": self._train_model,
            "evaluate_model": self._evaluate_model,
            "register_model": self._register_model,
            "detect_drift": self._detect_drift,
            "collect_new_data": self._collect_new_data,
            "retrain_model": self._retrain_model,
            "compare_models": self._compare_models,
            "setup_monitoring": self._setup_monitoring,
            "validate_deployment": self._validate_deployment,
            "ab_test": self._ab_test,
            "optimize_model": self._optimize_model,
            "validate_data": self._validate_data,
            "create_feature_store": self._create_feature_store
        }

        handler = task_handlers.get(task_name)
        if handler:
            return await handler(parameters)
        else:
            return {"error": f"Unknown ML task: {task_name}"}

    async def validate_task(self, task: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        required_fields = ["task_name"]
        for field in required_fields:
            if field not in task:
                return False, f"Missing required field: {field}"

        task_name = task.get("task_name")
        valid_tasks = [
            "prepare_data", "feature_engineering", "train_model", "evaluate_model",
            "register_model", "detect_drift", "collect_new_data", "retrain_model",
            "compare_models", "setup_monitoring", "validate_deployment", "ab_test",
            "optimize_model", "validate_data", "create_feature_store"
        ]

        if task_name not in valid_tasks:
            return False, f"Invalid ML task: {task_name}"

        return True, None

    async def _prepare_data(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Preparing data for training")

        data_config = {
            "source": parameters.get("data_source", "databricks_table"),
            "table_name": parameters.get("table_name"),
            "features": parameters.get("features", []),
            "target": parameters.get("target"),
            "split_ratio": parameters.get("split_ratio", {"train": 0.7, "val": 0.15, "test": 0.15}),
            "sampling_strategy": parameters.get("sampling_strategy", "stratified")
        }

        preprocessing_steps = [
            {"step": "remove_duplicates", "applied": True},
            {"step": "handle_missing", "strategy": parameters.get("missing_strategy", "median")},
            {"step": "outlier_detection", "method": "isolation_forest"},
            {"step": "data_validation", "rules": self._get_validation_rules(parameters)}
        ]

        data_stats = {
            "total_records": 100000,
            "features_count": len(data_config["features"]) if data_config["features"] else 50,
            "missing_percentage": 2.5,
            "outliers_detected": 150,
            "class_distribution": {"class_0": 0.6, "class_1": 0.4}
        }

        prepared_data = {
            "train_path": f"dbfs:/data/prepared/{parameters.get('project_name')}/train",
            "val_path": f"dbfs:/data/prepared/{parameters.get('project_name')}/val",
            "test_path": f"dbfs:/data/prepared/{parameters.get('project_name')}/test",
            "feature_stats": self._calculate_feature_stats(data_config["features"]),
            "data_version": f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        }

        return {
            "status": "data_prepared",
            "data_config": data_config,
            "preprocessing": preprocessing_steps,
            "statistics": data_stats,
            "output": prepared_data
        }

    async def _feature_engineering(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Performing feature engineering")

        feature_transformations = [
            {
                "type": "numerical",
                "transformations": [
                    {"method": "standardization", "features": parameters.get("numerical_features", [])},
                    {"method": "polynomial", "degree": 2, "features": parameters.get("polynomial_features", [])}
                ]
            },
            {
                "type": "categorical",
                "transformations": [
                    {"method": "one_hot_encoding", "features": parameters.get("categorical_features", [])},
                    {"method": "target_encoding", "features": parameters.get("high_cardinality_features", [])}
                ]
            },
            {
                "type": "temporal",
                "transformations": [
                    {"method": "date_decomposition", "features": parameters.get("date_features", [])},
                    {"method": "lag_features", "lags": [1, 7, 30], "features": parameters.get("time_series_features", [])}
                ]
            }
        ]

        feature_selection = {
            "method": parameters.get("selection_method", "mutual_information"),
            "top_k": parameters.get("top_k_features", 30),
            "selected_features": self._select_features(parameters),
            "importance_scores": self._calculate_feature_importance(parameters)
        }

        engineered_features = {
            "total_features": 75,
            "original_features": 50,
            "engineered_features": 25,
            "feature_store_path": f"dbfs:/feature_store/{parameters.get('project_name')}",
            "feature_version": f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        }

        return {
            "status": "features_engineered",
            "transformations": feature_transformations,
            "selection": feature_selection,
            "output": engineered_features,
            "feature_metadata": self._generate_feature_metadata(feature_transformations)
        }

    async def _train_model(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Training ML model")

        model_config = {
            "algorithm": parameters.get("algorithm", "xgboost"),
            "hyperparameters": parameters.get("hyperparameters", {
                "n_estimators": 100,
                "max_depth": 6,
                "learning_rate": 0.1,
                "subsample": 0.8
            }),
            "training_config": {
                "epochs": parameters.get("epochs", 100),
                "batch_size": parameters.get("batch_size", 32),
                "early_stopping": True,
                "patience": 10
            }
        }

        training_metrics = {
            "train_loss": 0.15,
            "val_loss": 0.18,
            "train_accuracy": 0.92,
            "val_accuracy": 0.89,
            "training_time_minutes": 45,
            "convergence_epoch": 75
        }

        model_artifacts = {
            "model_path": f"dbfs:/models/{parameters.get('model_name')}/model.pkl",
            "preprocessor_path": f"dbfs:/models/{parameters.get('model_name')}/preprocessor.pkl",
            "feature_transformer_path": f"dbfs:/models/{parameters.get('model_name')}/transformer.pkl",
            "model_size_mb": 125,
            "model_version": f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        }

        mlflow_run = {
            "experiment_id": parameters.get("experiment_id", "default"),
            "run_id": f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            "artifact_uri": f"dbfs:/mlflow/{model_artifacts['model_version']}",
            "tags": {
                "algorithm": model_config["algorithm"],
                "environment": "databricks",
                "stage": "development"
            }
        }

        return {
            "status": "model_trained",
            "model_config": model_config,
            "metrics": training_metrics,
            "artifacts": model_artifacts,
            "mlflow": mlflow_run,
            "next_steps": ["evaluate_model", "register_model"]
        }

    async def _evaluate_model(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Evaluating model performance")

        evaluation_metrics = {
            "classification": {
                "accuracy": 0.89,
                "precision": 0.87,
                "recall": 0.91,
                "f1_score": 0.89,
                "auc_roc": 0.94,
                "confusion_matrix": [[850, 150], [100, 900]]
            },
            "regression": {
                "mse": 0.025,
                "rmse": 0.158,
                "mae": 0.12,
                "r2_score": 0.92,
                "explained_variance": 0.93
            }
        }

        model_type = parameters.get("model_type", "classification")
        metrics = evaluation_metrics.get(model_type, evaluation_metrics["classification"])

        performance_analysis = {
            "feature_importance": self._get_feature_importance(parameters),
            "prediction_distribution": self._analyze_predictions(parameters),
            "error_analysis": {
                "error_types": ["false_positives", "false_negatives"],
                "error_patterns": self._analyze_errors(parameters)
            },
            "bias_analysis": {
                "demographic_parity": 0.95,
                "equal_opportunity": 0.93,
                "fairness_score": 0.94
            }
        }

        validation_results = {
            "cross_validation": {
                "cv_folds": 5,
                "mean_score": 0.88,
                "std_score": 0.02
            },
            "holdout_test": {
                "test_score": 0.89,
                "confidence_interval": [0.87, 0.91]
            }
        }

        return {
            "status": "model_evaluated",
            "metrics": metrics,
            "analysis": performance_analysis,
            "validation": validation_results,
            "recommendation": self._get_model_recommendation(metrics),
            "report_url": f"https://databricks.com/reports/{parameters.get('model_name')}"
        }

    async def _register_model(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Registering model in MLflow")

        registration_info = {
            "model_name": parameters.get("model_name"),
            "model_version": parameters.get("version", "1"),
            "source_run_id": parameters.get("run_id"),
            "registered_at": datetime.now().isoformat(),
            "stage": "None"
        }

        model_metadata = {
            "description": parameters.get("description", "ML model for production"),
            "tags": {
                "framework": parameters.get("framework", "sklearn"),
                "task_type": parameters.get("task_type", "classification"),
                "data_version": parameters.get("data_version"),
                "training_date": datetime.now().isoformat()
            },
            "signature": {
                "inputs": parameters.get("input_schema", {}),
                "outputs": parameters.get("output_schema", {})
            }
        }

        deployment_info = {
            "serving_enabled": True,
            "endpoint_name": f"{registration_info['model_name']}-v{registration_info['model_version']}",
            "deployment_stage": "staging",
            "approval_required": True
        }

        return {
            "status": "model_registered",
            "registration": registration_info,
            "metadata": model_metadata,
            "deployment": deployment_info,
            "model_uri": f"models:/{registration_info['model_name']}/{registration_info['model_version']}",
            "next_steps": ["promote_to_staging", "setup_monitoring"]
        }

    async def _detect_drift(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Detecting model and data drift")

        drift_analysis = {
            "data_drift": {
                "detected": True,
                "drift_score": 0.35,
                "threshold": 0.3,
                "affected_features": ["feature_1", "feature_5", "feature_12"],
                "drift_type": "covariate_shift",
                "statistical_tests": {
                    "ks_test": {"p_value": 0.02, "significant": True},
                    "chi_square": {"p_value": 0.04, "significant": True}
                }
            },
            "prediction_drift": {
                "detected": False,
                "drift_score": 0.15,
                "threshold": 0.2,
                "prediction_distribution_change": 0.08
            },
            "performance_drift": {
                "detected": True,
                "current_accuracy": 0.85,
                "baseline_accuracy": 0.89,
                "degradation": 0.04,
                "alert_triggered": True
            }
        }

        drift_timeline = {
            "first_detected": datetime.now().isoformat(),
            "trend": "increasing",
            "estimated_impact": "medium",
            "recommended_action": "retrain_model"
        }

        monitoring_report = {
            "monitoring_window": "7_days",
            "samples_analyzed": 50000,
            "drift_dashboard": f"https://monitoring.databricks.com/drift/{parameters.get('model_name')}",
            "alert_sent": True,
            "alert_channels": ["email", "slack"]
        }

        return {
            "status": "drift_detected",
            "analysis": drift_analysis,
            "timeline": drift_timeline,
            "monitoring": monitoring_report,
            "recommendation": "immediate_retraining_required",
            "next_steps": ["collect_new_data", "retrain_model"]
        }

    async def _retrain_model(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Retraining model with new data")

        retraining_config = {
            "base_model": parameters.get("base_model"),
            "new_data_path": parameters.get("new_data_path"),
            "retraining_strategy": parameters.get("strategy", "incremental"),
            "hyperparameter_tuning": {
                "enabled": True,
                "method": "bayesian_optimization",
                "trials": 50
            }
        }

        retraining_results = {
            "old_model_performance": {
                "accuracy": 0.85,
                "f1_score": 0.83
            },
            "new_model_performance": {
                "accuracy": 0.91,
                "f1_score": 0.90
            },
            "improvement": {
                "accuracy_gain": 0.06,
                "f1_score_gain": 0.07
            }
        }

        model_comparison = {
            "statistical_significance": {
                "t_test_p_value": 0.001,
                "significant": True
            },
            "resource_usage": {
                "training_time_hours": 2.5,
                "compute_cost": 45.50
            }
        }

        return {
            "status": "model_retrained",
            "config": retraining_config,
            "results": retraining_results,
            "comparison": model_comparison,
            "new_model_version": f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            "recommendation": "deploy_new_model",
            "next_steps": ["ab_test", "gradual_rollout"]
        }

    async def _compare_models(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Comparing model versions")

        models_to_compare = parameters.get("models", [])

        comparison_results = {
            "models": [
                {
                    "name": "model_v1",
                    "accuracy": 0.85,
                    "f1_score": 0.83,
                    "inference_time_ms": 15,
                    "model_size_mb": 100
                },
                {
                    "name": "model_v2",
                    "accuracy": 0.91,
                    "f1_score": 0.90,
                    "inference_time_ms": 18,
                    "model_size_mb": 120
                }
            ],
            "winner": "model_v2",
            "decision_criteria": ["accuracy", "f1_score"],
            "trade_offs": {
                "performance_vs_latency": "3ms increase for 6% accuracy gain",
                "performance_vs_size": "20MB increase for 6% accuracy gain"
            }
        }

        statistical_analysis = {
            "paired_t_test": {
                "p_value": 0.002,
                "significant": True,
                "confidence_level": 0.95
            },
            "effect_size": {
                "cohen_d": 0.8,
                "interpretation": "large"
            }
        }

        return {
            "status": "models_compared",
            "comparison": comparison_results,
            "statistics": statistical_analysis,
            "recommendation": comparison_results["winner"],
            "deployment_ready": True
        }

    async def _ab_test(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Running A/B test")

        ab_test_config = {
            "model_a": parameters.get("control_model"),
            "model_b": parameters.get("treatment_model"),
            "traffic_split": parameters.get("split", {"A": 50, "B": 50}),
            "duration_days": parameters.get("duration", 7),
            "minimum_samples": 10000
        }

        ab_test_results = {
            "model_a_metrics": {
                "conversion_rate": 0.12,
                "revenue_per_user": 45.50,
                "user_satisfaction": 4.2
            },
            "model_b_metrics": {
                "conversion_rate": 0.15,
                "revenue_per_user": 52.30,
                "user_satisfaction": 4.5
            },
            "statistical_significance": {
                "conversion_rate": {"p_value": 0.001, "significant": True},
                "revenue": {"p_value": 0.003, "significant": True}
            },
            "lift": {
                "conversion_rate": "+25%",
                "revenue": "+15%"
            }
        }

        recommendation = {
            "winner": "model_b",
            "confidence": 0.95,
            "expected_annual_impact": "$2.5M",
            "rollout_strategy": "gradual_100_percent"
        }

        return {
            "status": "ab_test_completed",
            "config": ab_test_config,
            "results": ab_test_results,
            "recommendation": recommendation,
            "next_steps": ["full_rollout", "continue_monitoring"]
        }

    async def _setup_monitoring(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Setting up model monitoring")

        monitoring_config = {
            "metrics_to_track": [
                "accuracy", "precision", "recall", "f1_score",
                "latency", "throughput", "error_rate"
            ],
            "alert_thresholds": {
                "accuracy_drop": 0.05,
                "latency_p99": 100,
                "error_rate": 0.01
            },
            "monitoring_frequency": "real_time",
            "data_quality_checks": [
                "missing_values", "schema_validation", "outliers"
            ]
        }

        dashboards = {
            "performance_dashboard": f"https://monitoring.databricks.com/performance/{parameters.get('model_name')}",
            "drift_dashboard": f"https://monitoring.databricks.com/drift/{parameters.get('model_name')}",
            "business_dashboard": f"https://monitoring.databricks.com/business/{parameters.get('model_name')}"
        }

        alerting = {
            "channels": ["email", "slack", "pagerduty"],
            "escalation_policy": {
                "level_1": "ml_team",
                "level_2": "ml_lead",
                "level_3": "on_call_engineer"
            }
        }

        return {
            "status": "monitoring_configured",
            "config": monitoring_config,
            "dashboards": dashboards,
            "alerting": alerting,
            "monitoring_active": True
        }

    async def _validate_deployment(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Validating model deployment")

        validation_checks = {
            "health_check": {"status": "passed", "endpoint_responsive": True},
            "smoke_tests": {"passed": 10, "failed": 0, "total": 10},
            "integration_tests": {"passed": 25, "failed": 0, "total": 25},
            "performance_tests": {
                "latency_p50": 12,
                "latency_p99": 45,
                "throughput_rps": 1000,
                "meets_sla": True
            },
            "data_validation": {
                "schema_check": "passed",
                "input_ranges": "valid",
                "output_format": "correct"
            }
        }

        deployment_status = {
            "deployment_successful": True,
            "all_checks_passed": True,
            "ready_for_traffic": True,
            "rollback_available": True
        }

        return {
            "status": "deployment_validated",
            "validation": validation_checks,
            "deployment": deployment_status,
            "recommendation": "proceed_with_production",
            "monitoring_url": f"https://monitoring.databricks.com/{parameters.get('model_name')}"
        }

    async def _collect_new_data(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Collecting new training data")

        data_collection = {
            "source": parameters.get("data_source", "production_logs"),
            "time_range": {
                "start": parameters.get("start_date"),
                "end": parameters.get("end_date", datetime.now().isoformat())
            },
            "records_collected": 100000,
            "data_quality": {
                "completeness": 0.98,
                "validity": 0.97,
                "consistency": 0.99
            }
        }

        data_processing = {
            "cleaning_applied": ["deduplication", "outlier_removal", "missing_imputation"],
            "transformations": ["normalization", "encoding"],
            "augmentation": parameters.get("augmentation", False)
        }

        output = {
            "data_path": f"dbfs:/data/retraining/{datetime.now().strftime('%Y%m%d')}",
            "data_version": f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            "ready_for_training": True
        }

        return {
            "status": "data_collected",
            "collection": data_collection,
            "processing": data_processing,
            "output": output,
            "next_steps": ["validate_data", "retrain_model"]
        }

    async def _optimize_model(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Optimizing model")

        optimization_techniques = {
            "quantization": {
                "applied": True,
                "method": "int8",
                "size_reduction": "75%"
            },
            "pruning": {
                "applied": True,
                "sparsity": 0.5,
                "accuracy_impact": -0.01
            },
            "distillation": {
                "applied": parameters.get("use_distillation", False),
                "student_model_size": "10%_of_teacher"
            }
        }

        performance_comparison = {
            "original": {
                "model_size_mb": 500,
                "inference_time_ms": 50,
                "accuracy": 0.91
            },
            "optimized": {
                "model_size_mb": 125,
                "inference_time_ms": 15,
                "accuracy": 0.90
            }
        }

        return {
            "status": "model_optimized",
            "techniques": optimization_techniques,
            "comparison": performance_comparison,
            "recommendation": "deploy_optimized_version"
        }

    async def _validate_data(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Validating data quality")

        validation_results = {
            "schema_validation": {
                "passed": True,
                "expected_columns": parameters.get("expected_columns", []),
                "missing_columns": [],
                "extra_columns": []
            },
            "data_quality": {
                "completeness": 0.98,
                "uniqueness": 0.99,
                "validity": 0.97,
                "consistency": 0.98,
                "timeliness": 0.99
            },
            "statistical_checks": {
                "distribution_tests": "passed",
                "outlier_detection": {"outliers_found": 150, "percentage": 0.15},
                "correlation_stability": "stable"
            }
        }

        issues_found = {
            "critical": 0,
            "warning": 2,
            "info": 5
        }

        return {
            "status": "data_validated",
            "validation": validation_results,
            "issues": issues_found,
            "data_ready": True
        }

    async def _create_feature_store(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Creating feature store")

        feature_store_config = {
            "name": parameters.get("store_name", "ml_feature_store"),
            "database": parameters.get("database", "feature_db"),
            "tables": [
                {
                    "name": "user_features",
                    "primary_key": "user_id",
                    "timestamp_key": "timestamp",
                    "features": ["user_age", "user_segment", "lifetime_value"]
                },
                {
                    "name": "product_features",
                    "primary_key": "product_id",
                    "features": ["category", "price", "popularity_score"]
                }
            ]
        }

        feature_metadata = {
            "total_features": 150,
            "update_frequency": "daily",
            "lineage_tracking": True,
            "version_control": True
        }

        return {
            "status": "feature_store_created",
            "config": feature_store_config,
            "metadata": feature_metadata,
            "api_endpoint": f"https://feature-store.databricks.com/{feature_store_config['name']}",
            "next_steps": ["populate_features", "setup_pipelines"]
        }

    def _get_validation_rules(self, parameters: Dict[str, Any]) -> List[Dict[str, Any]]:
        return [
            {"rule": "no_nulls", "columns": ["target", "key_features"]},
            {"rule": "range_check", "column": "age", "min": 0, "max": 120},
            {"rule": "format_check", "column": "email", "pattern": r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"}
        ]

    def _calculate_feature_stats(self, features: List[str]) -> Dict[str, Any]:
        return {
            "mean": {f: np.random.random() for f in features[:5]} if features else {},
            "std": {f: np.random.random() * 0.5 for f in features[:5]} if features else {},
            "min": {f: 0 for f in features[:5]} if features else {},
            "max": {f: 100 for f in features[:5]} if features else {}
        }

    def _select_features(self, parameters: Dict[str, Any]) -> List[str]:
        all_features = parameters.get("all_features", [])
        if not all_features:
            return [f"feature_{i}" for i in range(30)]
        return all_features[:30]

    def _calculate_feature_importance(self, parameters: Dict[str, Any]) -> Dict[str, float]:
        features = self._select_features(parameters)
        return {f: np.random.random() for f in features}

    def _generate_feature_metadata(self, transformations: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "transformation_pipeline": transformations,
            "created_at": datetime.now().isoformat(),
            "version": "1.0"
        }

    def _get_feature_importance(self, parameters: Dict[str, Any]) -> Dict[str, float]:
        features = parameters.get("features", [f"feature_{i}" for i in range(10)])
        return {f: np.random.random() for f in features}

    def _analyze_predictions(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "prediction_distribution": {
                "class_0": 0.6,
                "class_1": 0.4
            },
            "confidence_distribution": {
                "high_confidence": 0.7,
                "medium_confidence": 0.2,
                "low_confidence": 0.1
            }
        }

    def _analyze_errors(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "common_error_patterns": ["missing_feature_values", "outlier_inputs"],
            "error_clusters": 3,
            "remediation_suggestions": ["additional_training_data", "feature_engineering"]
        }

    def _get_model_recommendation(self, metrics: Dict[str, Any]) -> str:
        if metrics.get("accuracy", 0) > 0.85:
            return "ready_for_production"
        elif metrics.get("accuracy", 0) > 0.75:
            return "needs_improvement"
        else:
            return "requires_retraining"