"""
Stage 4: HELM Benchmark Evaluation

Evaluates the trained hallucination classifier on the HELM benchmark,
computing AUC-ROC and Pearson Correlation at sentence and passage levels.

Usage:
    python -m src.evaluation.evaluate_helm \
        --model_name llamabase7b \
        --classifier_path results/llamabase7b/checkpoints/best_model.pt \
        --output_path results/llamabase7b
"""

import os
import argparse
import json
import torch
import torch.nn.functional as F
import pandas as pd
from tqdm import tqdm

from src.training.model import HallucinationClassifier, get_input_size
from src.evaluation.metrics import (
    sentence_level_metrics, passage_level_metrics, format_results
)


def load_helm_data(helm_path, model_name):
    """Load HELM benchmark data and hidden states."""
    data_file = os.path.join(helm_path, "data", model_name, "data.json")
    hd_file = os.path.join(helm_path, "hd", model_name, "hd.json")

    if not os.path.exists(data_file):
        raise FileNotFoundError(f"HELM data not found: {data_file}")
    if not os.path.exists(hd_file):
        raise FileNotFoundError(f"HELM hidden states not found: {hd_file}")

    with open(data_file, encoding='utf-8') as f:
        data = json.load(f)
    with open(hd_file, encoding='utf-8') as f:
        hd = json.load(f)

    return data, hd


def evaluate_model(classifier, helm_data, helm_hd, device):
    """
    Run evaluation on HELM data using the trained classifier.

    Returns:
        tuple: (sentence_labels, sentence_scores, passages)
    """
    classifier.eval()
    all_sent_labels = []
    all_sent_scores = []
    passages = []

    for wiki_id in tqdm(helm_data.keys(), desc="Evaluating"):
        if wiki_id not in helm_hd:
            continue

        entry = helm_data[wiki_id]
        hd_entry = helm_hd[wiki_id]

        sentences = entry.get("sentences", [])
        hd_sentences = hd_entry.get("sentences", [])

        if len(sentences) != len(hd_sentences):
            continue

        passage_sent_labels = []
        passage_sent_scores = []

        for sent_data, hd_data in zip(sentences, hd_sentences):
            label = sent_data.get("label", 0)

            # Concatenate features
            hd_last = hd_data.get("hd_last_token", [])
            hd_mean = hd_data.get("hd_last_mean", [])

            if not hd_last or not hd_mean:
                continue

            features = torch.tensor(hd_last + hd_mean, dtype=torch.float32).unsqueeze(0).to(device)

            with torch.no_grad():
                score = classifier(features)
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

    return all_sent_labels, all_sent_scores, passages


def main(args):
    """Main HELM evaluation pipeline."""
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    # Determine which models to evaluate
    if args.model_name:
        models = [args.model_name]
    else:
        models_dir = os.path.join(args.helm_path, "data")
        models = sorted(os.listdir(models_dir)) if os.path.exists(models_dir) else []

    all_results = []

    for model_name in models:
        print(f"\nEvaluating {model_name}...")

        # Load classifier
        input_size = get_input_size(model_name)
        classifier = HallucinationClassifier.from_pretrained(
            args.classifier_path, input_size, device=device
        )

        # Load HELM data
        try:
            helm_data, helm_hd = load_helm_data(args.helm_path, model_name)
        except FileNotFoundError as e:
            print(f"  Skipping {model_name}: {e}")
            continue

        # Run evaluation
        sent_labels, sent_scores, passages = evaluate_model(
            classifier, helm_data, helm_hd, device
        )

        if not sent_labels:
            print(f"  No valid samples for {model_name}")
            continue

        # Compute metrics
        sent_metrics = sentence_level_metrics(sent_labels, sent_scores)
        pass_metrics = passage_level_metrics(passages)

        print(format_results(model_name, sent_metrics, pass_metrics))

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
    results_df.to_excel(os.path.join(args.output_path, "result_sent_halu.xlsx"), index=False)
    results_df.to_csv(os.path.join(args.output_path, "results_summary.csv"), index=False)

    print(f"\nResults saved to {args.output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate classifier on HELM benchmark")
    parser.add_argument("--model_name", type=str, default="llamabase7b")
    parser.add_argument("--classifier_path", type=str, required=True)
    parser.add_argument("--helm_path", type=str, default="data/helm")
    parser.add_argument("--output_path", type=str, default="results")
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()
    main(args)
