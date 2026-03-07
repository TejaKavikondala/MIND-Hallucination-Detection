"""
Chat template formatting and generation utilities.

Handles LLaMA-2 chat format ([INST]/[/INST] tags), Vicuna prompts,
and general generation helpers including probability/entropy extraction.
"""

import torch
import torch.nn.functional as F

# LLaMA-2 Chat template tokens
B_INST, E_INST = "[INST]", "[/INST]"
B_SYS, E_SYS = "<<SYS>>\n", "\n<</SYS>>\n\n"
SPECIAL_TAGS = [B_INST, E_INST, "<<SYS>>", "<</SYS>>"]


def chat_change(dialog, tokenizer):
    """
    Convert a dialog into tokenized IDs using LLaMA-2 chat format.

    Args:
        dialog: List of dicts with 'role' and 'content' keys
        tokenizer: HuggingFace tokenizer

    Returns:
        List of token ID lists (one per dialog)
    """
    prompt_tokens = []

    assert all([msg["role"] == "user" for msg in dialog[::2]]) and all(
        [msg["role"] == "assistant" for msg in dialog[1::2]]
    ), "Dialog must alternate user/assistant roles, starting with user."

    dialog_tokens = sum(
        [
            tokenizer.encode(
                f"{B_INST} {(prompt['content']).strip()} {E_INST} {(answer['content']).strip()} ",
            ) + [2]
            for prompt, answer in zip(dialog[::2], dialog[1::2])
        ],
        [],
    )

    assert dialog[-1]["role"] == "user", f"Last message must be from user, got {dialog[-1]['role']}"

    dialog_tokens += tokenizer.encode(
        f"{B_INST} {(dialog[-1]['content']).strip()} {E_INST}",
    )
    prompt_tokens.append(dialog_tokens)
    return prompt_tokens


def chat_change_with_answer(dialog, answer_, tokenizer):
    """
    Convert a dialog + answer into tokenized IDs using LLaMA-2 chat format.

    Args:
        dialog: List of dicts with 'role' and 'content' keys
        answer_: The answer text to append
        tokenizer: HuggingFace tokenizer

    Returns:
        List of token ID lists
    """
    prompt_tokens = []

    assert all([msg["role"] == "user" for msg in dialog[::2]]) and all(
        [msg["role"] == "assistant" for msg in dialog[1::2]]
    ), "Dialog must alternate user/assistant roles, starting with user."

    dialog_tokens = sum(
        [
            tokenizer.encode(
                f"{B_INST} {(prompt['content']).strip()} {E_INST} {(answer['content']).strip()} ",
            ) + [2]
            for prompt, answer in zip(dialog[::2], dialog[1::2])
        ],
        [],
    )

    assert dialog[-1]["role"] == "user", f"Last message must be from user, got {dialog[-1]['role']}"

    dialog_tokens += tokenizer.encode(
        f"{B_INST} {(dialog[-1]['content']).strip()} {E_INST} {answer_.strip()}",
    )
    prompt_tokens.append(dialog_tokens)
    return prompt_tokens


def generate_output(model_family, model, tokenizer, config, text, answer=None):
    """
    Generate model output for a given text input.

    Args:
        model_family: Model family identifier
        model: The loaded model
        tokenizer: The tokenizer
        config: Generation config dict
        text: Input text
        answer: Optional answer to append (for chat models)

    Returns:
        Model generation output
    """
    if "chat" not in model_family:
        assert answer is None
        input_id = tokenizer(text.strip(), return_tensors='pt')['input_ids'].tolist()
    else:
        if answer is None:
            input_id = chat_change([{"role": "user", "content": text.strip()}], tokenizer)
        else:
            input_id = chat_change_with_answer(
                [{"role": "user", "content": text.strip()}], answer.strip(), tokenizer
            )

    output = model.generate(torch.tensor(input_id).to(model.device), **config)
    return output


def get_probability_entropy(logit, token_ids, start_at):
    """
    Extract token-level probability and entropy from model logits.

    Args:
        logit: Model logits tensor [batch, seq_len, vocab_size]
        token_ids: List of token IDs for the generated sequence
        start_at: Index to start extraction from

    Returns:
        tuple: (probabilities_list, entropy_list)
    """
    probabilities = F.softmax(logit, dim=2)
    log_probabilities = torch.log(probabilities)
    entropy = -probabilities * log_probabilities
    entropy_sum = torch.sum(entropy, dim=-1)

    prob_list = []
    entropy_list = []

    for i, idx in enumerate(token_ids[1:]):
        if i < start_at - 1:
            continue
        prob_list.append(probabilities[0][i][idx].item())
        entropy_list.append(entropy_sum[0][i].item())

    return prob_list, entropy_list


def build_prompt(model_family, title):
    """
    Build a prompt string appropriate for the model family.

    Args:
        model_family: Model family identifier
        title: Wikipedia article title

    Returns:
        Prompt string or chat dialog list
    """
    if model_family == "vicuna":
        return (
            f"A chat between a curious user and an artificial intelligence assistant. "
            f"The assistant gives helpful, detailed, and polite answers to the user's questions.\n\n"
            f"USER: Question: Tell me something about {title}.\nAnswer: \nASSISTANT: "
        )
    elif "chat" in model_family:
        return [{"role": "user", "content": f"Question: Tell me something about {title}.\nAnswer: "}]
    else:
        return None  # Base models don't use a prompt wrapper
