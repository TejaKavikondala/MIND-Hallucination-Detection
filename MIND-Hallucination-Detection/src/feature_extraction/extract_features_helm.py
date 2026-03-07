"""
Stage 2: Hidden State Feature Extraction (HELM Benchmark)

Extracts internal state features for HELM benchmark data, including
hidden states, token probabilities, and entropy values during generation.

Usage:
    python -m src.feature_extraction.extract_features_helm \
        --model_family llamabase --model_type 7b
"""

import os
import argparse
import json
import torch
from tqdm import tqdm

from src.utils.model_loader import get_model
from src.utils.chat_templates import chat_change_with_answer, get_probability_entropy


def main(args):
    """Extract features from HELM benchmark data."""
    model_name = f"{args.model_family}{args.model_type}"
    print(f"Loading model: {model_name}")
    model, tokenizer, generation_config, _ = get_model(args.model_type, args.model_family, 128)

    # Load HELM data
    helm_data_path = os.path.join(args.helm_path, "data", model_name, "data.json")
    if not os.path.exists(helm_data_path):
        print(f"Error: HELM data not found at {helm_data_path}")
        return

    with open(helm_data_path, encoding='utf-8') as f:
        helm_data = json.load(f)

    # Load prompt mapping
    prompt_mapping = {}
    mapping_file = os.path.join(args.helm_path, "prompt_mapping.txt")
    if os.path.exists(mapping_file):
        with open(mapping_file, encoding='utf-8') as f:
            for line in f:
                if ": " in line:
                    wiki_id, prompt = line.strip().split(": ", 1)
                    prompt_mapping[wiki_id] = prompt

    output_dir = os.path.join(args.helm_path, "hd", model_name)
    os.makedirs(output_dir, exist_ok=True)

    results = {}
    generation_config_eval = dict(
        top_k=0, top_p=1.0, do_sample=False, num_beams=1,
        max_new_tokens=128, return_dict_in_generate=True,
    )

    print(f"\nExtracting HELM features for {model_name}...")
    for wiki_id, entry in tqdm(helm_data.items()):
        prompt = entry.get("prompt", prompt_mapping.get(wiki_id, ""))
        sentences = entry.get("sentences", [])

        sentence_features = []
        for sent_data in sentences:
            text = sent_data["sentence"]
            ids = tokenizer(text.strip(), return_tensors='pt')['input_ids'].tolist()

            with torch.no_grad():
                output = model(
                    torch.tensor(ids).to(model.device),
                    output_hidden_states=True
                )

            hd = output.hidden_states

            # Last token mean across layers
            hds = hd[1][0][-1].clone().detach()
            for i in range(2, len(hd)):
                hds += hd[i][0][-1].clone().detach()
            hds = hds / (len(hd) - 1)

            # Last layer mean pooling
            hds_mean = torch.mean(hd[-1][0], dim=0)

            sentence_features.append({
                "hd_last_token": hds.tolist(),
                "hd_last_mean": hds_mean.tolist(),
            })

        results[wiki_id] = {"sentences": sentence_features}

    # Save results
    output_file = os.path.join(output_dir, "hd.json")
    with open(output_file, "w+") as f:
        json.dump(results, f)
    print(f"Saved HELM features to {output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract features for HELM benchmark")
    parser.add_argument("--model_family", type=str, default="llamabase")
    parser.add_argument("--model_type", type=str, default="7b")
    parser.add_argument("--helm_path", type=str, default="data/helm")
    parser.add_argument("--gpu", type=str, default="0")
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    main(args)
