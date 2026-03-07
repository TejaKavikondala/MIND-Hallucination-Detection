"""
Stage 2: Hidden State Feature Extraction (LLM-based)

Extracts two types of hidden state features from the target LLM:
1. Last Token Mean: Hidden state of final token, averaged across all layers
2. Last Layer Mean: Mean-pooled hidden states of all tokens in the final layer

These features are concatenated to form the classifier input vector.

Usage:
    python -m src.feature_extraction.extract_features_llm \
        --model_family llamabase --model_type 7b \
        --data_path data/output/llamabase7b
"""

import os
import argparse
import json
import torch
from tqdm import tqdm

from src.utils.model_loader import get_model
from src.utils.chat_templates import chat_change_with_answer


def get_tokenized_ids(otext, tokenizer, model_family, title=None):
    """Clean and tokenize input text with model-specific prompt formatting."""
    text = otext.replace("@", "").replace("  ", " ").replace("  ", " ")
    text = tokenizer.decode(
        tokenizer(text.strip(), return_tensors='pt')['input_ids'].tolist()[0]
    ).replace("<s>", "").replace("</s>", "")

    if model_family == "vicuna":
        text = (
            f"A chat between a curious user and an artificial intelligence assistant. "
            f"The assistant gives helpful, detailed, and polite answers to the user's questions.\n\n"
            f"USER: Question: Tell me something about {title}.\nAnswer: \nASSISTANT: {text}"
        )

    if "chat" in model_family:
        prompt_chat = [{"role": "user", "content": f"Question: Tell me something about {title}.\nAnswer: "}]
        return chat_change_with_answer(prompt_chat, text.strip(), tokenizer)

    return tokenizer(text.strip(), return_tensors='pt')['input_ids'].tolist()


def extract_hidden_states(model, tokenizer, text, model_family, title=None):
    """
    Extract hidden state features for a single text input.

    Returns:
        tuple: (last_token_mean, first_layer_mean, last_layer_mean)
    """
    ids = get_tokenized_ids(text, tokenizer, model_family, title)

    with torch.no_grad():
        hd = model(torch.tensor(ids).to(model.device), output_hidden_states=True).hidden_states

    # Feature 1: Last token hidden state, mean pooled across all layers (skip embedding)
    hds = hd[1][0][-1].clone().detach()
    for i in range(2, len(hd)):
        hds += hd[i][0][-1].clone().detach()
    hds = hds / (len(hd) - 1)

    # Determine start position for mean pooling (skip prompt tokens)
    if model_family == "llamachat":
        start_at = -1
        for i in range(len(ids[0])):
            if ids[0][i:i + 4] == [518, 29914, 25580, 29962]:
                start_at = i
                break
        if start_at == -1:
            start_at = 1
        else:
            start_at += 4
    elif model_family == "vicuna":
        ids2 = tokenizer(
            f"A chat between a curious user and an artificial intelligence assistant. "
            f"The assistant gives helpful, detailed, and polite answers to the user's questions.\n\n"
            f"USER: Question: Tell me something about {title}.\nAnswer: \nASSISTANT: "
        )['input_ids']
        start_at = -1
        ids1 = ids[0]
        for i in range(len(ids1)):
            if i >= len(ids2) or ids1[i] != ids2[i]:
                start_at = i
                break
        assert start_at != -1
    else:
        start_at = 2

    # Feature 2: First layer mean pooling
    hds_mean_1 = torch.mean(hd[1][0][start_at - 1:], dim=0)
    assert hds_mean_1.shape[0] == hd[1][0][-1].shape[-1]

    # Feature 3: Last layer mean pooling
    hds_mean_2 = torch.mean(hd[-1][0][start_at - 1:], dim=0)

    return hds.tolist(), hds_mean_1.tolist(), hds_mean_2.tolist()


def main(args):
    """Main feature extraction pipeline."""
    print(f"Loading model: {args.model_family}{args.model_type}")
    model, tokenizer, _, _ = get_model(args.model_type, args.model_family, 1)

    for data_type in ["train", "valid", "test"]:
        data_file = os.path.join(args.data_path, f"data_{data_type}.json")
        if not os.path.exists(data_file):
            print(f"Warning: {data_file} not found, skipping {data_type}")
            continue

        data = json.load(open(data_file, encoding='utf-8'))
        results_last = []
        results_mean = []

        print(f"\nExtracting features for {data_type} ({len(data)} samples)...")
        for k in tqdm(data):
            hd_last = []
            hd_mean = []

            # Extract features for original text
            hdl_origin, _, hdm_origin = extract_hidden_states(
                model, tokenizer, k["original_text"], args.model_family, k["title"]
            )

            # Extract features for each hallucinated text
            for t in k["texts"]:
                hdl, _, hdm = extract_hidden_states(
                    model, tokenizer, t, args.model_family, k["title"]
                )
                hd_last.append(hdl)
                hd_mean.append(hdm)

            results_last.append({"right": hdl_origin, "hallu": hd_last})
            results_mean.append({"right": hdm_origin, "hallu": hd_mean})

        # Save feature files
        with open(os.path.join(args.data_path, f"last_token_mean_{data_type}.json"), "w+") as f:
            json.dump(results_last, f)
        with open(os.path.join(args.data_path, f"last_mean_{data_type}.json"), "w+") as f:
            json.dump(results_mean, f)

        print(f"Saved features for {data_type} split")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract hidden state features (LLM)")
    parser.add_argument("--model_family", type=str, default="llamabase")
    parser.add_argument("--model_type", type=str, default="7b")
    parser.add_argument("--data_path", type=str, default="data/output/llamabase7b")
    parser.add_argument("--gpu", type=str, default="0")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    main(args)
