"""
Unified model loading utility supporting multiple LLM families.

Supports: LLaMA-2, Vicuna, Falcon, GPT-J, MPT, OPT, Bloom, Baichuan, DistilBERT
"""

import torch
from transformers import (
    LlamaForCausalLM, LlamaTokenizer,
    AutoModelForCausalLM, AutoTokenizer, AutoConfig
)


# Model family -> HuggingFace path mapping
MODEL_PATHS = {
    "opt": {"7b": "facebook/opt-6.7b", "13b": "facebook/opt-13b"},
    "llamabase": {"7b": "meta-llama/Llama-2-7b-hf", "13b": "meta-llama/Llama-2-13b-hf"},
    "llamachat": {"7b": "meta-llama/Llama-2-7b-chat-hf", "13b": "meta-llama/Llama-2-13b-chat-hf"},
    "vicuna": {"7b": "lmsys/vicuna-7b-v1.5", "13b": "lmsys/vicuna-13b-v1.5"},
    "falcon": {"7b": "tiiuae/falcon-7b", "40b": "tiiuae/falcon-40b"},
    "gptj": {"6b": "EleutherAI/gpt-j-6b"},
    "mpt": {"7b": "mosaicml/mpt-7b"},
    "bloom": {"7b": "bigscience/bloom-7b1"},
}

# Special token IDs for entity boundary detection (model-specific)
AT_TOKEN_IDS = {
    "opt": [787, 1039],
    "llamabase": 732,
    "llamachat": 732,
    "vicuna": 732,
    "falcon": 0,
    "gptj": 2488,
    "mpt": [1214, 33],
    "bloom": [2566, 35],
}

# Hidden dimensions per model family/size
HIDDEN_DIMS = {
    "7b": 4096,
    "6b": 4096,
    "13b": 5120,
    "40b": 8192,
    "falcon_7b": 4544,
    "distilbert": 768,
}


def get_hidden_dim(model_family, model_type):
    """Return the hidden dimension for a given model family and type."""
    if model_family == "falcon":
        return HIDDEN_DIMS.get(f"falcon_{model_type}", 4544)
    if model_family == "distilbert":
        return HIDDEN_DIMS["distilbert"]
    return HIDDEN_DIMS.get(model_type, 4096)


def get_input_size(model_family, model_type):
    """Return the classifier input size (hidden_dim * 2 for concatenated features)."""
    return get_hidden_dim(model_family, model_type) * 2


def get_model(model_type, model_family, max_new_tokens=1):
    """
    Load a model, tokenizer, generation config, and special token ID.

    Args:
        model_type: Model size identifier (e.g., "7b", "13b")
        model_family: Model family identifier (e.g., "llamabase", "falcon")
        max_new_tokens: Maximum new tokens for generation config

    Returns:
        tuple: (model, tokenizer, generation_config, at_id)
    """
    # Resolve model path
    if model_family in MODEL_PATHS:
        model_path = MODEL_PATHS[model_family].get(model_type)
        if model_path is None:
            raise ValueError(f"Unknown model_type '{model_type}' for family '{model_family}'")
    else:
        model_path = f"meta-llama/Llama-2-{model_type}-chat-hf"

    # Resolve special token ID
    at_id = AT_TOKEN_IDS.get(model_family, 732)

    # Load model and tokenizer based on family
    if "llama" in model_family:
        model = LlamaForCausalLM.from_pretrained(
            model_path,
            load_in_8bit=False,
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
            device_map='auto'
        )
        tokenizer = LlamaTokenizer.from_pretrained(model_path)

    elif "baichuan" in model_family:
        tokenizer = AutoTokenizer.from_pretrained(
            model_path, padding_side="left", trust_remote_code=True
        )
        tokenizer.pad_token_id = 0 if tokenizer.pad_token_id is None else tokenizer.pad_token_id
        if tokenizer.pad_token_id == 64000:
            tokenizer.pad_token_id = 0
        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_path, config=config, torch_dtype=torch.float32,
            trust_remote_code=True, low_cpu_mem_usage=True, device_map="auto"
        )
        at_id = [3757, 92952]

    elif "mpt" in model_family:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, load_in_8bit=False, torch_dtype=torch.float32,
            low_cpu_mem_usage=True, trust_remote_code=True, device_map='auto'
        )
        tokenizer = AutoTokenizer.from_pretrained(model_path)

    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_path, load_in_8bit=False, torch_dtype=torch.float32,
            low_cpu_mem_usage=True, device_map='auto'
        )
        tokenizer = AutoTokenizer.from_pretrained(model_path)

    # Build generation config
    generation_config = dict(
        top_k=0,
        top_p=1.0,
        do_sample=False,
        num_beams=1,
        max_new_tokens=max_new_tokens,
        return_dict_in_generate=True,
        output_hidden_states=True,
        output_scores=True,
    )

    # Add EOS/PAD token IDs for models that need them
    if model_family in ("falcon", "gptj"):
        generation_config["eos_token_id"] = tokenizer.eos_token_id
        generation_config["pad_token_id"] = tokenizer.eos_token_id

    return model, tokenizer, generation_config, at_id
