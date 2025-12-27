import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from pathlib import Path

from exo.shared.types.worker.instances import BoundInstance
from exo.worker.download.download_utils import build_model_path
from exo.worker.runner.bootstrap import logger


def get_pytorch_model_id(model_id: str) -> str:
    """Convert MLX model ID to PyTorch-compatible model ID"""
    if "mlx-community/" not in model_id:
        return model_id
    
    # Map MLX models to their PyTorch equivalents with proper quantization
    model_map = {
        "mlx-community/Llama-3.2-1B-Instruct-4bit": "unsloth/Llama-3.2-1B-Instruct-bnb-4bit",
        "mlx-community/Llama-3.2-3B-Instruct-4bit": "unsloth/Llama-3.2-3B-Instruct-bnb-4bit",
        "mlx-community/Meta-Llama-3.1-8B-Instruct-4bit": "unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit",
        "mlx-community/Phi-3-mini-128k-instruct-4bit": "microsoft/Phi-3-mini-128k-instruct",
    }
    
    return model_map.get(model_id, model_id)


def initialize_pytorch(bound_instance: BoundInstance):
    """Initialize PyTorch model and tokenizer"""
    shard_metadata = bound_instance.bound_shard
    model_id = shard_metadata.model_meta.model_id
    
    logger.info(f"Original model ID: {model_id}")
    
    # Convert to PyTorch-compatible model
    pytorch_model_id = get_pytorch_model_id(model_id)
    logger.info(f"Using PyTorch model: {pytorch_model_id}")
    
    # Detect device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")
    
    # Load tokenizer
    logger.info("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        pytorch_model_id,
        trust_remote_code=True,
    )
    
    # Ensure pad token is set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Load model
    logger.info("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        pytorch_model_id,
        trust_remote_code=True,
        device_map="auto" if device == "cuda" else None,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    )
    
    if device == "cpu":
        model = model.to(device)
    
    model.eval()
    
    logger.info(f"Model loaded successfully on {device}")
    
    # Return device as the third parameter (replaces sampler in MLX)
    return model, tokenizer, device


def pytorch_force_oom():
    """Force an OOM for testing"""
    huge_tensor = torch.randn(100000, 100000).cuda()
    return huge_tensor
