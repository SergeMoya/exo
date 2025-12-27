from typing import Any, Protocol
import torch
from transformers import PreTrainedModel, PreTrainedTokenizer

class Model(Protocol):
    """Protocol for PyTorch models"""
    def forward(self, *args, **kwargs) -> Any: ...
    def generate(self, *args, **kwargs) -> Any: ...

class TokenizerWrapper:
    """Wrapper for HuggingFace tokenizers to match MLX interface"""
    def __init__(self, tokenizer: PreTrainedTokenizer):
        self.tokenizer = tokenizer
        self.bos_token = tokenizer.bos_token
        self.eos_token_ids = [tokenizer.eos_token_id] if tokenizer.eos_token_id else []
        
    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=add_special_tokens)
    
    def decode(self, tokens: list[int], skip_special_tokens: bool = True) -> str:
        return self.tokenizer.decode(tokens, skip_special_tokens=skip_special_tokens)
    
    def apply_chat_template(
        self,
        messages_dicts: list[dict[str, Any]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        return self.tokenizer.apply_chat_template(
            messages_dicts,
            tokenize=tokenize,
            add_generation_prompt=add_generation_prompt,
        )
