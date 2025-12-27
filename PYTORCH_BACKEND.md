# PyTorch/CUDA Backend for exo

This adds support for running exo on Windows and Linux systems with NVIDIA GPUs.

## Features
- Automatic platform detection (macOS uses MLX, Linux/Windows uses PyTorch)
- CUDA GPU support via PyTorch and transformers
- 4-bit quantization using bitsandbytes
- Automatic model mapping from MLX models to PyTorch equivalents
- Full compatibility with existing exo API and dashboard
- Streaming token generation

## Architecture

The implementation adds a platform detection layer that automatically selects the appropriate inference engine:

- **macOS (Darwin)**: Uses MLX backend (original implementation)
- **Linux/Windows**: Uses new PyTorch backend with CUDA support

## Files Added/Modified

### New Files:
- `src/exo/worker/engines/pytorch/` - Complete PyTorch inference engine
  - `__init__.py` - Type definitions and wrapper classes
  - `constants.py` - PyTorch engine constants
  - `utils_pytorch.py` - Model loading and initialization
  - `generator/generate.py` - Token generation and streaming
- `src/exo/worker/runner/runner_platform.py` - Platform detection
- `src/exo/worker/runner/runner_imports.py` - Dynamic engine imports

### Modified Files:
- `src/exo/worker/runner/runner.py` - Updated to use platform-agnostic imports

## Installation

### Prerequisites
```bash
# Install uv for dependency management
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install Rust (nightly)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
rustup toolchain install nightly

# Install Node.js
curl -fsSL https://deb.nodesource.com/setup_lts.x | sudo -E bash -
sudo apt install -y nodejs
```

### Additional Python Dependencies
```bash
uv pip install torch transformers bitsandbytes accelerate
```

### Build and Run
```bash
# Clone and build dashboard
git clone https://github.com/exo-explore/exo
cd exo/dashboard && npm install && npm run build && cd ..

# Run exo
uv run exo
```

## Model Mapping

The PyTorch backend automatically maps MLX model IDs to their PyTorch equivalents:

| MLX Model | PyTorch Model |
|-----------|---------------|
| `mlx-community/Llama-3.2-1B-Instruct-4bit` | `unsloth/Llama-3.2-1B-Instruct-bnb-4bit` |
| `mlx-community/Llama-3.2-3B-Instruct-4bit` | `unsloth/Llama-3.2-3B-Instruct-bnb-4bit` |
| `mlx-community/Meta-Llama-3.1-8B-Instruct-4bit` | `unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit` |

More mappings can be easily added in `src/exo/worker/engines/pytorch/utils_pytorch.py`.

## Usage

Once running, exo works identically on all platforms:
```bash
# Access the dashboard
http://localhost:52415

# Use the API
curl -X POST http://localhost:52415/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "mlx-community/Llama-3.2-1B-Instruct-4bit",
    "messages": [{"role": "user", "content": "Hello!"}],
    "stream": true
  }'
```

## Performance

Tested on Windows 11 + WSL2 Ubuntu with NVIDIA RTX 4070 Laptop GPU (8GB VRAM):

- **Model Loading**: ~40 seconds for Llama 3.2 1B (4-bit)
- **Inference Speed**: Smooth streaming token generation
- **Memory Usage**: Efficient with 4-bit quantization (~1GB VRAM)
- **CUDA Utilization**: Full GPU acceleration confirmed

## Testing

1. Start exo: `uv run exo`
2. Verify CUDA detection in logs: `Using device: cuda`
3. Create instance and test chat completion
4. Verify streaming responses in dashboard

## Tested Configurations

- **OS**: Windows 11 (22H2) + WSL2 Ubuntu 24.04
- **GPU**: NVIDIA GeForce RTX 4070 Laptop GPU (8GB VRAM)
- **CUDA**: 12.5
- **Driver**: 555.97
- **Python**: 3.13.11
- **PyTorch**: 2.9.1+cu121

## Limitations

- Currently CPU-only on Linux without CUDA (GPU support requires NVIDIA GPU)
- AMD GPU support not yet implemented
- Model quantization limited to bitsandbytes 4-bit/8-bit formats

## Future Improvements

- AMD ROCm support
- Intel GPU support
- Additional quantization formats (GGUF, GPTQ)
- Automatic model download and caching optimization
- Multi-GPU support

## Contributing

This implementation demonstrates how to add new inference backends to exo. The modular design makes it easy to add support for additional platforms and accelerators.

## License

Same as exo (Apache 2.0)

## Acknowledgments

- Built on top of the excellent exo framework by exo labs
- Uses HuggingFace transformers and bitsandbytes
- Tested with unsloth's quantized models
