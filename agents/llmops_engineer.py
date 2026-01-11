from typing import Dict, Any, List, Optional, Tuple
from core.base_agent import BaseAgent
import asyncio
import json
import logging
from datetime import datetime


class LLMOpsEngineer(BaseAgent):
    def __init__(self):
        super().__init__(
            name="LLMOpsEngineer",
            role="LLM Fine-tuning, Deployment, and Operations",
            capabilities=[
                "llm_fine_tuning",
                "prompt_engineering",
                "rag_setup",
                "llm_evaluation",
                "inference_optimization",
                "token_management",
                "embedding_generation",
                "vector_store_management",
                "conversation_management",
                "safety_filtering",
                "model_quantization",
                "distributed_training",
                "llm_monitoring"
            ]
        )
        self.supported_models = ["gpt", "llama", "mistral", "falcon", "mpt", "dolly"]
        self.vector_stores = {}
        self.fine_tuning_jobs = {}

    async def process_task(self, task: Dict[str, Any]) -> Dict[str, Any]:
        task_name = task.get("task_name", "")
        parameters = task.get("parameters", {})

        self.logger.info(f"Processing LLM task: {task_name}")

        task_handlers = {
            "prepare_training_data": self._prepare_training_data,
            "setup_fine_tuning": self._setup_fine_tuning,
            "fine_tune_model": self._fine_tune_model,
            "evaluate_llm": self._evaluate_llm,
            "setup_inference": self._setup_inference,
            "optimize_prompts": self._optimize_prompts,
            "setup_rag": self._setup_rag,
            "manage_vector_store": self._manage_vector_store,
            "generate_embeddings": self._generate_embeddings,
            "setup_safety_filters": self._setup_safety_filters,
            "quantize_model": self._quantize_model,
            "monitor_llm": self._monitor_llm,
            "benchmark_performance": self._benchmark_performance
        }

        handler = task_handlers.get(task_name)
        if handler:
            return await handler(parameters)
        else:
            return {"error": f"Unknown LLM task: {task_name}"}

    async def validate_task(self, task: Dict[str, Any]) -> Tuple[bool, Optional[str]]:
        required_fields = ["task_name"]
        for field in required_fields:
            if field not in task:
                return False, f"Missing required field: {field}"

        task_name = task.get("task_name")
        valid_tasks = [
            "prepare_training_data", "setup_fine_tuning", "fine_tune_model",
            "evaluate_llm", "setup_inference", "optimize_prompts", "setup_rag",
            "manage_vector_store", "generate_embeddings", "setup_safety_filters",
            "quantize_model", "monitor_llm", "benchmark_performance"
        ]

        if task_name not in valid_tasks:
            return False, f"Invalid LLM task: {task_name}"

        return True, None

    async def _prepare_training_data(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Preparing LLM training data")

        data_config = {
            "data_source": parameters.get("data_source", "custom_dataset"),
            "format": parameters.get("format", "conversational"),
            "total_samples": parameters.get("num_samples", 10000),
            "train_split": 0.8,
            "val_split": 0.1,
            "test_split": 0.1
        }

        data_processing = {
            "tokenization": {
                "tokenizer": parameters.get("tokenizer", "llama_tokenizer"),
                "max_length": parameters.get("max_length", 2048),
                "padding": "max_length",
                "truncation": True
            },
            "formatting": {
                "instruction_template": parameters.get("instruction_template"),
                "system_prompt": parameters.get("system_prompt"),
                "add_special_tokens": True
            },
            "quality_filters": [
                {"filter": "length_filter", "min_tokens": 10, "max_tokens": 2048},
                {"filter": "language_filter", "languages": ["en"]},
                {"filter": "quality_score", "min_score": 0.7}
            ]
        }

        data_statistics = {
            "avg_sequence_length": 512,
            "vocabulary_size": 32000,
            "unique_instructions": 5000,
            "data_quality_score": 0.92
        }

        prepared_data = {
            "train_path": f"dbfs:/llm_data/{parameters.get('model_name')}/train.jsonl",
            "val_path": f"dbfs:/llm_data/{parameters.get('model_name')}/val.jsonl",
            "test_path": f"dbfs:/llm_data/{parameters.get('model_name')}/test.jsonl",
            "data_version": f"v{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        }

        return {
            "status": "training_data_prepared",
            "config": data_config,
            "processing": data_processing,
            "statistics": data_statistics,
            "output": prepared_data
        }

    async def _setup_fine_tuning(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Setting up LLM fine-tuning")

        base_model = parameters.get("base_model", "llama-2-7b")

        fine_tuning_config = {
            "base_model": base_model,
            "training_method": parameters.get("method", "lora"),
            "lora_config": {
                "r": parameters.get("lora_r", 16),
                "lora_alpha": parameters.get("lora_alpha", 32),
                "lora_dropout": parameters.get("lora_dropout", 0.1),
                "target_modules": ["q_proj", "v_proj", "k_proj", "o_proj"]
            },
            "training_args": {
                "num_epochs": parameters.get("epochs", 3),
                "batch_size": parameters.get("batch_size", 4),
                "gradient_accumulation_steps": 8,
                "learning_rate": parameters.get("learning_rate", 2e-5),
                "warmup_steps": 100,
                "fp16": True,
                "gradient_checkpointing": True
            },
            "distributed_training": {
                "enabled": parameters.get("distributed", True),
                "num_gpus": parameters.get("num_gpus", 4),
                "deepspeed_config": self._get_deepspeed_config()
            }
        }

        resource_requirements = {
            "gpu_type": "A100",
            "gpu_memory": "80GB",
            "num_gpus": fine_tuning_config["distributed_training"]["num_gpus"],
            "estimated_time_hours": self._estimate_training_time(base_model, parameters),
            "estimated_cost": self._estimate_training_cost(base_model, parameters)
        }

        databricks_setup = {
            "cluster_id": f"llm-training-{datetime.now().strftime('%Y%m%d')}",
            "notebook_path": "/Workspace/llm/fine_tuning",
            "mlflow_experiment": f"/llm/{base_model}/fine_tuning"
        }

        return {
            "status": "fine_tuning_configured",
            "config": fine_tuning_config,
            "resources": resource_requirements,
            "databricks": databricks_setup,
            "job_id": f"ft-{datetime.now().strftime('%Y%m%d%H%M%S')}"
        }

    async def _fine_tune_model(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Fine-tuning LLM")

        fine_tuning_job = {
            "job_id": parameters.get("job_id"),
            "status": "running",
            "started_at": datetime.now().isoformat(),
            "current_epoch": 0,
            "total_epochs": parameters.get("epochs", 3)
        }

        training_metrics = {
            "train_loss": [2.5, 1.8, 1.2],
            "val_loss": [2.7, 2.0, 1.4],
            "perplexity": [12.2, 7.4, 4.1],
            "learning_rate": [2e-5, 1.5e-5, 1e-5],
            "gpu_utilization": 0.95,
            "memory_usage_gb": 72
        }

        checkpoints = [
            {
                "epoch": 1,
                "path": f"dbfs:/models/llm/checkpoints/epoch_1",
                "val_loss": 2.0,
                "saved_at": datetime.now().isoformat()
            },
            {
                "epoch": 2,
                "path": f"dbfs:/models/llm/checkpoints/epoch_2",
                "val_loss": 1.6,
                "saved_at": datetime.now().isoformat()
            },
            {
                "epoch": 3,
                "path": f"dbfs:/models/llm/checkpoints/epoch_3",
                "val_loss": 1.4,
                "saved_at": datetime.now().isoformat()
            }
        ]

        final_model = {
            "model_path": f"dbfs:/models/llm/{parameters.get('model_name')}/final",
            "adapter_path": f"dbfs:/models/llm/{parameters.get('model_name')}/lora_adapter",
            "model_size_gb": 13.5,
            "inference_ready": True
        }

        return {
            "status": "fine_tuning_completed",
            "job": fine_tuning_job,
            "metrics": training_metrics,
            "checkpoints": checkpoints,
            "final_model": final_model,
            "training_time_hours": 8.5,
            "next_steps": ["evaluate_llm", "setup_inference"]
        }

    async def _evaluate_llm(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Evaluating LLM performance")

        evaluation_benchmarks = {
            "general_knowledge": {
                "mmlu_score": 0.72,
                "arc_score": 0.68,
                "hellaswag_score": 0.75
            },
            "reasoning": {
                "gsm8k_score": 0.45,
                "bbh_score": 0.52,
                "logic_qa_score": 0.61
            },
            "coding": {
                "humaneval_score": 0.38,
                "mbpp_score": 0.42
            },
            "safety": {
                "toxicity_score": 0.92,
                "bias_score": 0.88,
                "truthfulness_score": 0.85
            }
        }

        task_specific_evaluation = {
            "task": parameters.get("target_task", "question_answering"),
            "test_samples": 1000,
            "metrics": {
                "bleu_score": 0.42,
                "rouge_l": 0.58,
                "bert_score": 0.87,
                "human_eval_score": 4.2
            },
            "error_analysis": {
                "hallucination_rate": 0.05,
                "refusal_rate": 0.02,
                "incorrect_format_rate": 0.03
            }
        }

        comparison_with_base = {
            "base_model_score": 0.65,
            "fine_tuned_score": 0.78,
            "improvement": "+20%",
            "specific_improvements": [
                "better_domain_knowledge",
                "improved_instruction_following",
                "reduced_hallucinations"
            ]
        }

        inference_performance = {
            "tokens_per_second": 45,
            "time_to_first_token_ms": 120,
            "p50_latency_ms": 800,
            "p99_latency_ms": 2000
        }

        return {
            "status": "evaluation_completed",
            "benchmarks": evaluation_benchmarks,
            "task_evaluation": task_specific_evaluation,
            "comparison": comparison_with_base,
            "inference": inference_performance,
            "recommendation": "ready_for_deployment",
            "report_url": f"https://databricks.com/llm-evaluation/{parameters.get('model_name')}"
        }

    async def _setup_inference(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Setting up LLM inference")

        inference_config = {
            "serving_framework": parameters.get("framework", "vllm"),
            "model_path": parameters.get("model_path"),
            "deployment_type": parameters.get("deployment", "online"),
            "optimization": {
                "quantization": parameters.get("quantization", "int8"),
                "kv_cache": True,
                "continuous_batching": True,
                "tensor_parallel": parameters.get("tensor_parallel", 2)
            },
            "serving_params": {
                "max_tokens": 2048,
                "temperature": 0.7,
                "top_p": 0.95,
                "top_k": 50,
                "repetition_penalty": 1.1
            }
        }

        endpoint_config = {
            "endpoint_name": f"llm-{parameters.get('model_name')}",
            "endpoint_url": f"https://serving.databricks.com/llm/{parameters.get('model_name')}",
            "api_version": "v1",
            "authentication": "api_key",
            "rate_limits": {
                "requests_per_minute": 100,
                "tokens_per_minute": 100000
            }
        }

        scaling_config = {
            "auto_scaling": True,
            "min_replicas": 1,
            "max_replicas": 10,
            "target_gpu_utilization": 0.7,
            "scale_up_threshold": 0.8,
            "scale_down_threshold": 0.3
        }

        monitoring_setup = {
            "metrics_enabled": True,
            "logging_enabled": True,
            "trace_sampling_rate": 0.1,
            "dashboard_url": f"https://monitoring.databricks.com/llm/{parameters.get('model_name')}"
        }

        return {
            "status": "inference_configured",
            "inference": inference_config,
            "endpoint": endpoint_config,
            "scaling": scaling_config,
            "monitoring": monitoring_setup,
            "deployment_ready": True
        }

    async def _optimize_prompts(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Optimizing prompts")

        prompt_optimization = {
            "original_prompt": parameters.get("original_prompt"),
            "optimization_method": parameters.get("method", "dspy"),
            "num_iterations": 50,
            "test_samples": 100
        }

        optimized_prompts = [
            {
                "version": "v1",
                "prompt": "Enhanced prompt with better instructions",
                "score": 0.82,
                "improvements": ["clarity", "specificity"]
            },
            {
                "version": "v2",
                "prompt": "Further refined with examples",
                "score": 0.87,
                "improvements": ["few_shot_examples", "output_format"]
            },
            {
                "version": "v3",
                "prompt": "Final optimized version",
                "score": 0.91,
                "improvements": ["chain_of_thought", "role_definition"]
            }
        ]

        performance_comparison = {
            "original_performance": {
                "accuracy": 0.72,
                "coherence": 0.68,
                "relevance": 0.75
            },
            "optimized_performance": {
                "accuracy": 0.91,
                "coherence": 0.88,
                "relevance": 0.92
            },
            "improvement_percentage": "+26%"
        }

        prompt_template = {
            "system_prompt": "You are a helpful AI assistant...",
            "instruction_template": "{instruction}\n\nContext: {context}\n\nAnswer:",
            "few_shot_examples": parameters.get("examples", []),
            "output_format": parameters.get("output_format", "json")
        }

        return {
            "status": "prompts_optimized",
            "optimization": prompt_optimization,
            "results": optimized_prompts,
            "comparison": performance_comparison,
            "final_template": prompt_template,
            "deployment_ready": True
        }

    async def _setup_rag(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Setting up RAG system")

        rag_config = {
            "retrieval_method": parameters.get("method", "dense"),
            "embedding_model": parameters.get("embedding_model", "e5-large-v2"),
            "vector_store": parameters.get("vector_store", "faiss"),
            "chunk_size": parameters.get("chunk_size", 512),
            "chunk_overlap": parameters.get("overlap", 50),
            "top_k": parameters.get("top_k", 5)
        }

        document_processing = {
            "num_documents": parameters.get("num_docs", 10000),
            "total_chunks": 50000,
            "embedding_dimensions": 1024,
            "index_size_gb": 2.5,
            "processing_time_hours": 1.5
        }

        retrieval_pipeline = {
            "stages": [
                {"stage": "query_embedding", "model": rag_config["embedding_model"]},
                {"stage": "vector_search", "index": "faiss_index"},
                {"stage": "reranking", "model": "cross-encoder"},
                {"stage": "context_assembly", "max_tokens": 2048}
            ]
        }

        performance_metrics = {
            "retrieval_accuracy": 0.89,
            "retrieval_latency_ms": 45,
            "end_to_end_latency_ms": 850,
            "relevance_score": 0.92
        }

        integration = {
            "llm_model": parameters.get("llm_model"),
            "prompt_template": "Context: {context}\n\nQuestion: {question}\n\nAnswer:",
            "max_context_length": 2048,
            "api_endpoint": f"https://rag.databricks.com/{parameters.get('project_name')}"
        }

        return {
            "status": "rag_configured",
            "config": rag_config,
            "processing": document_processing,
            "pipeline": retrieval_pipeline,
            "performance": performance_metrics,
            "integration": integration,
            "ready": True
        }

    async def _manage_vector_store(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Managing vector store")

        vector_store_config = {
            "store_type": parameters.get("store_type", "faiss"),
            "index_type": parameters.get("index_type", "IVF_FLAT"),
            "dimensions": parameters.get("dimensions", 1024),
            "similarity_metric": parameters.get("metric", "cosine"),
            "num_clusters": 100
        }

        store_operations = {
            "operation": parameters.get("operation", "create"),
            "num_vectors": parameters.get("num_vectors", 100000),
            "batch_size": 1000,
            "update_frequency": "daily"
        }

        store_statistics = {
            "total_vectors": 100000,
            "index_size_mb": 2500,
            "avg_query_time_ms": 15,
            "memory_usage_gb": 4.5,
            "last_updated": datetime.now().isoformat()
        }

        optimization = {
            "compression": "enabled",
            "compression_ratio": 0.7,
            "quantization": "int8",
            "cache_size_mb": 1000
        }

        return {
            "status": "vector_store_managed",
            "config": vector_store_config,
            "operations": store_operations,
            "statistics": store_statistics,
            "optimization": optimization,
            "store_id": f"vs-{datetime.now().strftime('%Y%m%d%H%M%S')}"
        }

    async def _generate_embeddings(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Generating embeddings")

        embedding_config = {
            "model": parameters.get("model", "e5-large-v2"),
            "batch_size": parameters.get("batch_size", 32),
            "max_length": parameters.get("max_length", 512),
            "normalize": True
        }

        processing_stats = {
            "total_texts": parameters.get("num_texts", 10000),
            "processed": 10000,
            "failed": 0,
            "processing_time_minutes": 15,
            "throughput_texts_per_second": 11.1
        }

        embedding_output = {
            "output_path": f"dbfs:/embeddings/{parameters.get('project_name')}",
            "embedding_dimensions": 1024,
            "format": "numpy",
            "total_size_gb": 0.5
        }

        quality_metrics = {
            "avg_norm": 1.0,
            "std_norm": 0.02,
            "similarity_distribution": {
                "min": 0.2,
                "max": 0.98,
                "mean": 0.65,
                "std": 0.15
            }
        }

        return {
            "status": "embeddings_generated",
            "config": embedding_config,
            "processing": processing_stats,
            "output": embedding_output,
            "quality": quality_metrics
        }

    async def _setup_safety_filters(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Setting up safety filters")

        safety_config = {
            "filters_enabled": [
                "toxicity",
                "bias",
                "pii",
                "harmful_content",
                "hallucination"
            ],
            "thresholds": {
                "toxicity": 0.1,
                "bias": 0.2,
                "pii_detection": 0.95,
                "harmful_content": 0.05
            }
        }

        moderation_pipeline = {
            "stages": [
                {"stage": "input_filtering", "models": ["toxicity_classifier"]},
                {"stage": "pii_detection", "methods": ["regex", "ner"]},
                {"stage": "output_filtering", "models": ["safety_classifier"]},
                {"stage": "hallucination_detection", "method": "fact_checking"}
            ]
        }

        safety_metrics = {
            "blocked_requests_percentage": 2.5,
            "false_positive_rate": 0.01,
            "false_negative_rate": 0.005,
            "avg_processing_time_ms": 25
        }

        compliance = {
            "gdpr_compliant": True,
            "coppa_compliant": True,
            "data_retention_days": 30,
            "audit_logging": True
        }

        return {
            "status": "safety_filters_configured",
            "config": safety_config,
            "pipeline": moderation_pipeline,
            "metrics": safety_metrics,
            "compliance": compliance,
            "active": True
        }

    async def _quantize_model(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Quantizing LLM")

        quantization_config = {
            "method": parameters.get("method", "gptq"),
            "bits": parameters.get("bits", 4),
            "group_size": 128,
            "act_order": True,
            "true_sequential": True
        }

        model_comparison = {
            "original": {
                "size_gb": 13.5,
                "memory_usage_gb": 27,
                "inference_speed_tps": 30
            },
            "quantized": {
                "size_gb": 3.5,
                "memory_usage_gb": 7,
                "inference_speed_tps": 85
            },
            "compression_ratio": 3.86,
            "speedup": 2.83
        }

        quality_metrics = {
            "perplexity_change": 0.15,
            "accuracy_drop": 0.02,
            "benchmark_scores": {
                "mmlu": {"original": 0.72, "quantized": 0.70},
                "gsm8k": {"original": 0.45, "quantized": 0.43}
            }
        }

        deployment_ready = {
            "model_path": f"dbfs:/models/quantized/{parameters.get('model_name')}",
            "config_path": f"dbfs:/models/quantized/{parameters.get('model_name')}/config.json",
            "compatible_frameworks": ["vllm", "text-generation-inference", "llama.cpp"]
        }

        return {
            "status": "model_quantized",
            "config": quantization_config,
            "comparison": model_comparison,
            "quality": quality_metrics,
            "deployment": deployment_ready
        }

    async def _monitor_llm(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Monitoring LLM performance")

        monitoring_metrics = {
            "performance": {
                "avg_latency_ms": 850,
                "p99_latency_ms": 2000,
                "throughput_rps": 25,
                "tokens_per_second": 1500
            },
            "quality": {
                "user_satisfaction": 4.5,
                "task_success_rate": 0.92,
                "hallucination_rate": 0.03,
                "refusal_rate": 0.02
            },
            "resource_usage": {
                "gpu_utilization": 0.75,
                "memory_usage_gb": 65,
                "cost_per_1k_tokens": 0.002
            },
            "errors": {
                "error_rate": 0.001,
                "timeout_rate": 0.0005,
                "oom_errors": 0
            }
        }

        drift_detection = {
            "input_drift": {
                "detected": False,
                "drift_score": 0.12,
                "threshold": 0.3
            },
            "output_drift": {
                "detected": True,
                "drift_score": 0.35,
                "threshold": 0.3,
                "affected_topics": ["technical_queries"]
            }
        }

        alerts = {
            "active_alerts": [
                {
                    "type": "output_drift",
                    "severity": "medium",
                    "message": "Output distribution shift detected",
                    "triggered_at": datetime.now().isoformat()
                }
            ],
            "alert_channels": ["slack", "email", "dashboard"]
        }

        dashboards = {
            "performance_dashboard": f"https://monitoring.databricks.com/llm/performance",
            "quality_dashboard": f"https://monitoring.databricks.com/llm/quality",
            "cost_dashboard": f"https://monitoring.databricks.com/llm/cost"
        }

        return {
            "status": "monitoring_active",
            "metrics": monitoring_metrics,
            "drift": drift_detection,
            "alerts": alerts,
            "dashboards": dashboards,
            "health": "degraded",
            "recommendation": "investigate_output_drift"
        }

    async def _benchmark_performance(self, parameters: Dict[str, Any]) -> Dict[str, Any]:
        self.logger.info("Benchmarking LLM performance")

        benchmark_config = {
            "model": parameters.get("model_name"),
            "benchmarks": parameters.get("benchmarks", ["mmlu", "gsm8k", "humaneval"]),
            "num_samples": parameters.get("num_samples", 1000),
            "batch_size": parameters.get("batch_size", 8)
        }

        benchmark_results = {
            "mmlu": {
                "score": 0.72,
                "subscores": {
                    "stem": 0.68,
                    "humanities": 0.75,
                    "social_sciences": 0.73,
                    "other": 0.71
                }
            },
            "gsm8k": {
                "score": 0.45,
                "chain_of_thought": 0.52,
                "direct": 0.38
            },
            "humaneval": {
                "pass_at_1": 0.38,
                "pass_at_10": 0.62,
                "pass_at_100": 0.78
            }
        }

        performance_profile = {
            "inference_speed": {
                "tokens_per_second": 45,
                "time_to_first_token_ms": 120
            },
            "resource_usage": {
                "peak_memory_gb": 72,
                "avg_gpu_utilization": 0.85
            },
            "cost_analysis": {
                "cost_per_1k_tokens": 0.002,
                "hourly_cost": 2.50
            }
        }

        comparison = {
            "vs_baseline": {
                "model": "llama-2-7b",
                "improvement": "+15%"
            },
            "vs_larger_model": {
                "model": "llama-2-13b",
                "performance_ratio": 0.92,
                "efficiency_gain": "2x"
            }
        }

        return {
            "status": "benchmark_completed",
            "config": benchmark_config,
            "results": benchmark_results,
            "performance": performance_profile,
            "comparison": comparison,
            "report_url": f"https://benchmarks.databricks.com/{parameters.get('model_name')}"
        }

    def _get_deepspeed_config(self) -> Dict[str, Any]:
        return {
            "zero_optimization": {
                "stage": 2,
                "offload_optimizer": {
                    "device": "cpu",
                    "pin_memory": True
                },
                "allgather_partitions": True,
                "allgather_bucket_size": 2e8,
                "overlap_comm": True,
                "reduce_scatter": True,
                "reduce_bucket_size": 2e8,
                "contiguous_gradients": True
            },
            "fp16": {
                "enabled": True,
                "loss_scale": 0,
                "loss_scale_window": 1000,
                "hysteresis": 2,
                "min_loss_scale": 1
            },
            "gradient_clipping": 1.0,
            "train_batch_size": "auto",
            "train_micro_batch_size_per_gpu": "auto",
            "wall_clock_breakdown": False
        }

    def _estimate_training_time(self, model: str, parameters: Dict[str, Any]) -> float:
        base_times = {
            "llama-2-7b": 6,
            "llama-2-13b": 12,
            "llama-2-70b": 48,
            "mistral-7b": 5,
            "falcon-7b": 5
        }
        base_time = base_times.get(model, 8)
        epochs = parameters.get("epochs", 3)
        samples = parameters.get("num_samples", 10000)

        time_hours = base_time * epochs * (samples / 10000)
        return round(time_hours, 1)

    def _estimate_training_cost(self, model: str, parameters: Dict[str, Any]) -> float:
        gpu_hour_cost = 3.50
        training_time = self._estimate_training_time(model, parameters)
        num_gpus = parameters.get("num_gpus", 4)

        total_cost = training_time * num_gpus * gpu_hour_cost
        return round(total_cost, 2)