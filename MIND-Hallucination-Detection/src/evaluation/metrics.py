"""
Evaluation metrics for hallucination detection.

Computes AUC-ROC and Pearson Correlation at both sentence and passage levels.
"""

import numpy as np
from sklearn.metrics import roc_auc_score
from scipy.stats import pearsonr


def compute_auc_roc(labels, scores):
    """
    Compute Area Under the ROC Curve.

    Args:
        labels: Binary ground truth labels (0/1)
        scores: Predicted hallucination scores (probabilities)

    Returns:
        float: AUC-ROC score
    """
    if len(set(labels)) < 2:
        return 0.0
    return roc_auc_score(labels, scores)


def compute_pearson_correlation(labels, scores):
    """
    Compute Pearson Correlation Coefficient.

    Args:
        labels: Ground truth labels (binary or continuous)
        scores: Predicted scores

    Returns:
        float: Pearson correlation coefficient
    """
    if len(labels) < 2 or np.std(labels) == 0 or np.std(scores) == 0:
        return 0.0
    corr, _ = pearsonr(labels, scores)
    return corr


def sentence_level_metrics(sentence_labels, sentence_scores):
    """
    Compute sentence-level evaluation metrics.

    Args:
        sentence_labels: List of binary labels per sentence
        sentence_scores: List of hallucination scores per sentence

    Returns:
        dict: {'auc': float, 'corr': float}
    """
    auc = compute_auc_roc(sentence_labels, sentence_scores)
    corr = compute_pearson_correlation(sentence_labels, sentence_scores)
    return {"auc": auc, "corr": corr}


def passage_level_metrics(passages):
    """
    Compute passage-level evaluation metrics.

    A passage is considered hallucinated if any of its sentences is hallucinated.

    Args:
        passages: List of dicts, each with 'sentence_labels' and 'sentence_scores'

    Returns:
        dict: {'auc': float, 'corr': float}
    """
    passage_labels = []
    passage_scores = []

    for passage in passages:
        sent_labels = passage["sentence_labels"]
        sent_scores = passage["sentence_scores"]

        # Passage label: 1 if any sentence is hallucinated
        p_label = 1 if any(l == 1 for l in sent_labels) else 0
        # Passage score: max hallucination score across sentences
        p_score = max(sent_scores) if sent_scores else 0.0

        passage_labels.append(p_label)
        passage_scores.append(p_score)

    auc = compute_auc_roc(passage_labels, passage_scores)
    corr = compute_pearson_correlation(passage_labels, passage_scores)
    return {"auc": auc, "corr": corr}


def format_results(model_name, sent_metrics, pass_metrics):
    """Format results as a printable summary string."""
    lines = [
        f"\n{'='*60}",
        f"Results for {model_name}",
        f"{'='*60}",
        f"Sentence Level  | AUC: {sent_metrics['auc']:.4f} | Corr: {sent_metrics['corr']:.4f}",
        f"Passage Level   | AUC: {pass_metrics['auc']:.4f} | Corr: {pass_metrics['corr']:.4f}",
        f"{'='*60}",
    ]
    return "\n".join(lines)
