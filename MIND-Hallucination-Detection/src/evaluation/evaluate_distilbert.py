"""
Stage 4: DistilBERT Evaluation on HELM Benchmark

Evaluates the DistilBERT-based hallucination classifier on HELM,
computing AUC-ROC and Pearson Correlation metrics.

Usage:
    python -m src.evaluation.evaluate_distilbert \
        --classifier_path results/distilbert/checkpoints/best_model.pt \
        --output_path results/distilbert
"""

import os
import argparse
import json
import torch
import torch.nn.functional as F
import pandas as pd
from tqdm import tqdm
from transformers import DistilBertTokenizer, DistilBertModel

from src.training.model import HallucinationClassifier
from src.evaluation.metrics import (
    sentence_level_metrics, passage_level_metrics, format_results
)


def extract_distilbert_features(model, tokenizer, text, device):
    """Extract DistilBERT hidden state features for a single text."""
    inputs = tokenizer(text.strip(), return_tensors='pt', truncation=True, max_length=512)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True)

    hidden_states = outputs.hidden_states

    # Last token mean across layers
    last_token_mean = hidden_states[1][0][-1].clone()
    for i in range(2, len(hidden_states)):
        last_token_mean += hidden_states[i][0][-1].clone()
    last_token_mean = last_token_mean / (len(hidden_states) - 1)

    # Last layer mean pooling
    last_layer_mean = torch.mean(hidden_states[-1][0], dim=0)

    return last_token_mean.tolist() + last_layer_mean.tolist()


def main(args):
    """Main DistilBERT evaluation pipeline."""
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # Load DistilBERT for feature extraction
    print("Loading DistilBERT model...")
    tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")
    bert_model = DistilBertModel.from_pretrained("distilbert-base-uncased").to(device)
    bert_model.eval()

    # Load trained classifier
    input_size = 768 * 2  # DistilBERT hidden dim * 2
    classifier = HallucinationClassifier.from_pretrained(
        args.classifier_path, input_size, device=device
    )
    classifier.eval()

    # Evaluate across available HELM models
    models_dir = os.path.join(args.helm_path, "data")
    if not os.path.exists(models_dir):
        print(f"Error: HELM data directory not found at {models_dir}")
        return

    model_dirs = sorted(os.listdir(models_dir))
    all_results = []

    for model_name in model_dirs:
        data_file = os.path.join(models_dir, model_name, "data.json")
        if not os.path.exists(data_file):
            continue

        print(f"\nEvaluating DistilBERT classifier on {model_name}...")

        with open(data_file, encoding='utf-8') as f:
            helm_data = json.load(f)

        all_sent_labels = []
        all_sent_scores = []
        passages = []

        for wiki_id in tqdm(helm_data.keys()):
            entry = helm_data[wiki_id]
            sentences = entry.get("sentences", [])

            passage_sent_labels = []
            passage_sent_scores = []

            for sent_data in sentences:
                label = sent_data.get("label", 0)
                text = sent_data.get("sentence", "")

                if not text:
                    continue

                # Extract features using DistilBERT
                features = extract_distilbert_features(bert_model, tokenizer, text, device)
                features_tensor = torch.tensor(features, dtype=torch.float32).unsqueeze(0).to(device)

                with torch.no_grad():
                    score = classifier(features_tensor)
                    hallu_prob = F.softmax(score, dim=1)[0, 1].item()

                all_sent_labels.append(label)
                all_sent_scores.append(hallu_prob)
                passage_sent_labels.append(label)
                passage_sent_scores.append(hallu_prob)

            if passage_sent_labels:
                passages.append({
                    "sentence_labels": passage_sent_labels,
                    "sentence_scores": passage_sent_scores,
                })

        if not all_sent_labels:
            continue

        sent_metrics = sentence_level_metrics(all_sent_labels, all_sent_scores)
        pass_metrics = passage_level_metrics(passages)

        print(format_results(f"DistilBERT on {model_name}", sent_metrics, pass_metrics))

        all_results.append({
            "model": model_name,
            "sent_auc": sent_metrics["auc"],
            "sent_corr": sent_metrics["corr"],
            "pass_auc": pass_metrics["auc"],
            "pass_corr": pass_metrics["corr"],
        })

    # Save results
    os.makedirs(args.output_path, exist_ok=True)
    results_df = pd.DataFrame(all_results)
    results_df.to_excel(os.path.join(args.output_path, "distilbert_results.xlsx"), index=False)
    results_df.to_csv(os.path.join(args.output_path, "distilbert_results.csv"), index=False)
    print(f"\nResults saved to {args.output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate DistilBERT classifier on HELM")
    parser.add_argument("--classifier_path", type=str, required=True)
    parser.add_argument("--helm_path", type=str, default="data/helm")
    parser.add_argument("--output_path", type=str, default="results/distilbert")
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()
    main(args)
