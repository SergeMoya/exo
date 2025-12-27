"""Platform-aware imports for inference engines"""
from exo.worker.runner.runner_platform import get_inference_engine

engine = get_inference_engine()

if engine == "mlx":
    from exo.worker.engines.mlx.generator.generate import mlx_generate, warmup_inference as mlx_warmup
    from exo.worker.engines.mlx.utils_mlx import initialize_mlx, mlx_force_oom
    
    # Wrap to maintain consistent interface
    def generate_fn(model, tokenizer, sampler, task):
        return mlx_generate(model=model, tokenizer=tokenizer, sampler=sampler, task=task)
    
    def warmup_inference(model, tokenizer, sampler):
        return mlx_warmup(model=model, tokenizer=tokenizer, sampler=sampler)
    
    initialize_fn = initialize_mlx
    force_oom_fn = mlx_force_oom
    
elif engine == "pytorch":
    from exo.worker.engines.pytorch.generator.generate import pytorch_generate, warmup_inference as pytorch_warmup
    from exo.worker.engines.pytorch.utils_pytorch import initialize_pytorch, pytorch_force_oom
    
    # Wrap to maintain consistent interface (device is passed as sampler parameter)
    def generate_fn(model, tokenizer, sampler, task):
        # sampler is actually device for PyTorch
        return pytorch_generate(model=model, tokenizer=tokenizer, task=task, device=sampler)
    
    def warmup_inference(model, tokenizer, sampler):
        # sampler is actually device for PyTorch
        return pytorch_warmup(model=model, tokenizer=tokenizer, device=sampler)
    
    initialize_fn = initialize_pytorch
    force_oom_fn = pytorch_force_oom
    
else:
    raise ValueError(f"Unknown inference engine: {engine}")
