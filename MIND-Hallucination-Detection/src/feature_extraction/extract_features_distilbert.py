"""
Stage 2: Hidden State Feature Extraction (DistilBERT)

Extracts hidden state features from DistilBERT for both original and
hallucinated sentences. Uses the model's hidden representations from
the sequence classification forward pass.

Usage:
    python -m src.feature_extraction.extract_features_distilbert \
        --data_path data/output/distilbert
"""

import os
import argparse
import json
import torch
from tqdm import tqdm
from transformers import DistilBertTokenizer, DistilBertModel


def extract_hidden_states(model, tokenizer, text, device):
    """
    Extract hidden state features from DistilBERT.

    Returns:
        tuple: (last_token_mean, last_layer_mean)
    """
    inputs = tokenizer(text.strip(), return_tensors='pt', truncation=True, max_length=512)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)

    hidden_states = outputs.hidden_states  # tuple of (num_layers+1) tensors

    # Feature 1: Last token hidden state, averaged across all layers (skip embedding)
    last_token_mean = hidden_states[1][0][-1].clone()
    for i in range(2, len(hidden_states)):
        last_token_mean += hidden_states[i][0][-1].clone()
    last_token_mean = last_token_mean / (len(hidden_states) - 1)

    # Feature 2: Last layer, mean pooled across all tokens
    last_layer_mean = torch.mean(hidden_states[-1][0], dim=0)

    return last_token_mean.tolist(), last_layer_mean.tolist()


def main(args):
    """Main DistilBERT feature extraction pipeline."""
    print("Loading DistilBERT model...")
    tokenizer = DistilBertTokenizer.from_pretrained(args.model_name)
    model = DistilBertModel.from_pretrained(args.model_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    for data_type in ["train", "valid", "test"]:
        data_file = os.path.join(args.data_path, f"data_{data_type}.json")
        if not os.path.exists(data_file):
            print(f"Warning: {data_file} not found, skipping {data_type}")
            continue

        data = json.load(open(data_file, encoding='utf-8'))
        results_last = []
        results_mean = []

        print(f"\nExtracting DistilBERT features for {data_type} ({len(data)} samples)...")
        for k in tqdm(data):
            hd_last = []
            hd_mean = []

            # Clean text (remove hallucination markers)
            original_text = k["original_text"].replace("@@", "").strip()
            hdl_origin, hdm_origin = extract_hidden_states(model, tokenizer, original_text, device)

            for t in k["texts"]:
                clean_text = t.replace("@@", "").strip()
                hdl, hdm = extract_hidden_states(model, tokenizer, clean_text, device)
                hd_last.append(hdl)
                hd_mean.append(hdm)

            results_last.append({"right": hdl_origin, "hallu": hd_last})
            results_mean.append({"right": hdm_origin, "hallu": hd_mean})

        with open(os.path.join(args.data_path, f"last_token_mean_{data_type}.json"), "w+") as f:
            json.dump(results_last, f)
        with open(os.path.join(args.data_path, f"last_mean_{data_type}.json"), "w+") as f:
            json.dump(results_mean, f)

        print(f"Saved DistilBERT features for {data_type} split")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract hidden state features (DistilBERT)")
    parser.add_argument("--model_name", type=str, default="distilbert-base-uncased")
    parser.add_argument("--data_path", type=str, default="data/output/distilbert")
    parser.add_argument("--gpu", type=str, default="0")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    main(args)
