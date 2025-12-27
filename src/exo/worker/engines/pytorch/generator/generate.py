from typing import Any, Callable, Generator, cast, get_args
import torch
from transformers import PreTrainedModel, PreTrainedTokenizer, TextIteratorStreamer
from threading import Thread

from exo.shared.types.api import ChatCompletionMessage, FinishReason
from exo.shared.types.tasks import ChatCompletionTaskParams
from exo.shared.types.worker.runner_response import GenerationResponse
from exo.worker.engines.pytorch.constants import MAX_TOKENS
from exo.worker.runner.bootstrap import logger


def apply_chat_template(
    tokenizer: PreTrainedTokenizer,
    chat_task_data: ChatCompletionTaskParams,
) -> str:
    """Apply chat template to messages"""
    messages = [
        {"role": msg.role, "content": msg.content}
        for msg in chat_task_data.messages
    ]
    
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    return prompt


def warmup_inference(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    device: str = "cuda",
) -> int:
    """Warmup the inference engine"""
    content = "Prompt to warm up the inference engine. Repeat this."
    
    warmup_prompt = apply_chat_template(
        tokenizer=tokenizer,
        chat_task_data=ChatCompletionTaskParams(
            model="",
            messages=[
                ChatCompletionMessage(
                    role="user",
                    content=content,
                )
            ],
        ),
    )
    
    logger.info("Generating warmup tokens")
    
    inputs = tokenizer(warmup_prompt, return_tensors="pt").to(device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=50,
            do_sample=True,
            temperature=0.7,
            pad_token_id=tokenizer.eos_token_id,
        )
    
    tokens_generated = outputs.shape[1] - inputs.input_ids.shape[1]
    logger.info(f"Generated {tokens_generated} warmup tokens")
    
    return tokens_generated


def pytorch_generate(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    task: ChatCompletionTaskParams,
    device: str = "cuda",
) -> Generator[GenerationResponse, None, None]:
    """Generate tokens using PyTorch/transformers"""
    logger.info(f"task_params: {task}")
    
    prompt = apply_chat_template(
        tokenizer=tokenizer,
        chat_task_data=task,
    )
    
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    max_tokens = task.max_tokens or MAX_TOKENS
    
    # Use TextIteratorStreamer for streaming generation
    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
    )
    
    generation_kwargs = {
        **inputs,
        "max_new_tokens": max_tokens,
        "do_sample": True,
        "temperature": task.temperature or 0.7,
        "streamer": streamer,
        "pad_token_id": tokenizer.eos_token_id,
    }
    
    # Start generation in a separate thread
    thread = Thread(target=model.generate, kwargs=generation_kwargs)
    thread.start()
    
    # Stream tokens as they're generated
    token_count = 0
    full_text = ""
    
    for text in streamer:
        full_text += text
        token_count += 1
        
        logger.info(f"Generated token: {text}")
        
        yield GenerationResponse(
            text=text,
            token=token_count,
            finish_reason=None,
        )
    
    # Final token with finish reason
    yield GenerationResponse(
        text="",
        token=token_count,
        finish_reason="stop",
    )
    
    thread.join()
