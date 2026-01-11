import asyncio
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import MLOpsAgentSystem


async def fine_tune_llm():
    """Example: Fine-tune an LLM for domain-specific tasks"""

    system = MLOpsAgentSystem()
    await system.initialize()

    print("Starting LLM fine-tuning workflow...")

    prepare_data = await system.run_agent_task(
        "LLMOpsEngineer",
        "prepare_training_data",
        {
            "data_source": "custom_dataset",
            "num_samples": 10000,
            "format": "conversational",
            "model_name": "customer_service_llm",
            "max_length": 2048,
            "system_prompt": "You are a helpful customer service assistant."
        }
    )
    print(f"Data preparation: {prepare_data['status']}")

    fine_tuning_params = {
        "model_name": "customer_service_llm",
        "base_model": "llama-2-7b",
        "method": "lora",
        "epochs": 3,
        "batch_size": 4,
        "learning_rate": 2e-5,
        "lora_r": 16,
        "lora_alpha": 32,
        "num_gpus": 4,
        "distributed": True
    }

    result = await system.execute_workflow("LLM_FINE_TUNING", fine_tuning_params)

    print(f"\nFine-tuning Status: {result['status']}")

    if result['status'] == 'completed':
        print("\nFine-tuning Results:")
        for step, step_result in result.get('results', {}).items():
            print(f"  {step}: {step_result.get('status', 'N/A')}")

    await system.shutdown()


async def setup_rag_system():
    """Example: Set up a RAG (Retrieval-Augmented Generation) system"""

    system = MLOpsAgentSystem()
    await system.initialize()

    print("Setting up RAG system...")

    generate_embeddings = await system.run_agent_task(
        "LLMOpsEngineer",
        "generate_embeddings",
        {
            "model": "e5-large-v2",
            "num_texts": 50000,
            "batch_size": 32,
            "project_name": "knowledge_base"
        }
    )
    print(f"Embeddings generated: {generate_embeddings['status']}")

    vector_store = await system.run_agent_task(
        "LLMOpsEngineer",
        "manage_vector_store",
        {
            "operation": "create",
            "store_type": "faiss",
            "dimensions": 1024,
            "num_vectors": 50000,
            "metric": "cosine"
        }
    )
    print(f"Vector store created: {vector_store['status']}")

    rag_setup = await system.run_agent_task(
        "LLMOpsEngineer",
        "setup_rag",
        {
            "project_name": "customer_support_rag",
            "llm_model": "customer_service_llm",
            "embedding_model": "e5-large-v2",
            "vector_store": "faiss",
            "chunk_size": 512,
            "top_k": 5
        }
    )
    print(f"RAG system setup: {rag_setup['status']}")
    print(f"API Endpoint: {rag_setup['integration']['api_endpoint']}")

    await system.shutdown()


async def optimize_and_deploy_llm():
    """Example: Optimize and deploy an LLM for production"""

    system = MLOpsAgentSystem()
    await system.initialize()

    print("Optimizing LLM for production deployment...")

    quantize = await system.run_agent_task(
        "LLMOpsEngineer",
        "quantize_model",
        {
            "model_name": "customer_service_llm",
            "method": "gptq",
            "bits": 4
        }
    )
    print(f"Quantization: {quantize['status']}")
    print(f"Size reduction: {quantize['comparison']['compression_ratio']}x")
    print(f"Speed improvement: {quantize['comparison']['speedup']}x")

    optimize_prompts = await system.run_agent_task(
        "LLMOpsEngineer",
        "optimize_prompts",
        {
            "original_prompt": "Answer the customer's question",
            "method": "dspy",
            "num_iterations": 50,
            "examples": [
                {"input": "How do I reset my password?", "output": "To reset your password..."},
                {"input": "What's your return policy?", "output": "Our return policy allows..."}
            ]
        }
    )
    print(f"Prompt optimization: {optimize_prompts['status']}")
    print(f"Performance improvement: {optimize_prompts['comparison']['improvement_percentage']}")

    setup_inference = await system.run_agent_task(
        "LLMOpsEngineer",
        "setup_inference",
        {
            "model_name": "customer_service_llm",
            "model_path": "dbfs:/models/quantized/customer_service_llm",
            "framework": "vllm",
            "deployment": "online",
            "quantization": "int4",
            "tensor_parallel": 2
        }
    )
    print(f"Inference setup: {setup_inference['status']}")
    print(f"Endpoint URL: {setup_inference['endpoint']['endpoint_url']}")

    deploy = await system.run_agent_task(
        "DevOpsEngineer",
        "deploy_llm_endpoint",
        {
            "model_name": "customer_service_llm",
            "model_size": "7b",
            "gpu_type": "A100",
            "num_gpus": 2,
            "batch_size": 32,
            "max_tokens": 2048
        }
    )
    print(f"Deployment: {deploy['status']}")
    print(f"Production endpoint: {deploy['endpoint_url']}")

    await system.shutdown()


async def monitor_llm_performance():
    """Example: Monitor LLM performance and detect issues"""

    system = MLOpsAgentSystem()
    await system.initialize()

    print("Monitoring LLM performance...")

    benchmark = await system.run_agent_task(
        "LLMOpsEngineer",
        "benchmark_performance",
        {
            "model_name": "customer_service_llm",
            "benchmarks": ["mmlu", "gsm8k", "humaneval"],
            "num_samples": 1000
        }
    )
    print(f"Benchmark results:")
    for test, scores in benchmark['results'].items():
        print(f"  {test}: {scores.get('score', 'N/A')}")

    monitoring = await system.run_agent_task(
        "LLMOpsEngineer",
        "monitor_llm",
        {
            "model_name": "customer_service_llm"
        }
    )
    print(f"\nMonitoring status: {monitoring['status']}")
    print(f"Health: {monitoring['health']}")

    if monitoring['drift']['output_drift']['detected']:
        print("\nOutput drift detected!")
        print(f"Affected topics: {monitoring['drift']['output_drift']['affected_topics']}")
        print(f"Recommendation: {monitoring['recommendation']}")

    safety_filters = await system.run_agent_task(
        "LLMOpsEngineer",
        "setup_safety_filters",
        {
            "model_name": "customer_service_llm",
            "filters": ["toxicity", "bias", "pii", "hallucination"]
        }
    )
    print(f"\nSafety filters: {safety_filters['status']}")
    print(f"Compliance: GDPR={safety_filters['compliance']['gdpr_compliant']}, "
          f"COPPA={safety_filters['compliance']['coppa_compliant']}")

    await system.shutdown()


if __name__ == "__main__":
    print("MLOps Agent System - LLM Operations Examples\n")
    print("1. Fine-tune LLM")
    print("2. Set up RAG system")
    print("3. Optimize and deploy LLM")
    print("4. Monitor LLM performance")

    choice = input("\nSelect example (1-4): ")

    if choice == "1":
        asyncio.run(fine_tune_llm())
    elif choice == "2":
        asyncio.run(setup_rag_system())
    elif choice == "3":
        asyncio.run(optimize_and_deploy_llm())
    elif choice == "4":
        asyncio.run(monitor_llm_performance())
    else:
        print("Invalid choice")