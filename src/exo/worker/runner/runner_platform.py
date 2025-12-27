import sys
import platform

def get_inference_engine():
    """Determine which inference engine to use based on platform"""
    system = platform.system()
    
    if system == "Darwin":
        # macOS - use MLX
        return "mlx"
    else:
        # Linux/Windows - use PyTorch
        return "pytorch"
