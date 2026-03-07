"""
MLP Classifier for Hallucination Detection.

A lightweight 4-layer multi-layer perceptron that takes concatenated
hidden state features as input and predicts binary hallucination labels.
"""

import torch.nn as nn

# Input dimensions for supported model families
INPUT_SIZE_MAP = {
    "llamabase7b": 4096 * 2,
    "llamabase13b": 5120 * 2,
    "llamachat7b": 4096 * 2,
    "llamachat13b": 5120 * 2,
    "vicuna7b": 4096 * 2,
    "vicuna13b": 5120 * 2,
    "falcon7b": 4544 * 2,
    "falcon40b": 8192 * 2,
    "gptj6b": 4096 * 2,
    "mpt7b": 4096 * 2,
    "opt7b": 4096 * 2,
    "opt13b": 5120 * 2,
    "bloom7b": 4096 * 2,
    "distilbert": 768 * 2,
}


def get_input_size(model_name):
    """Get the input dimension for a given model name."""
    if model_name in INPUT_SIZE_MAP:
        return INPUT_SIZE_MAP[model_name]
    # Default: try to infer from name
    if "13b" in model_name:
        return 5120 * 2
    if "40b" in model_name:
        return 8192 * 2
    if "distilbert" in model_name.lower():
        return 768 * 2
    return 4096 * 2  # Default for 7b models


class HallucinationClassifier(nn.Module):
    """
    4-layer MLP for binary hallucination classification.

    Architecture: input → Dropout → Linear(256) → ReLU →
                  Linear(128) → ReLU → Linear(64) → ReLU → Linear(2)

    Args:
        input_size: Dimension of concatenated feature vector (hidden_dim * 2)
        dropout: Dropout probability (default: 0.2)
    """

    def __init__(self, input_size, dropout=0.2):
        super().__init__()

        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(self, x):
        return self.classifier(x)

    @classmethod
    def from_pretrained(cls, path, input_size, dropout=0.2, device="cpu"):
        """Load a pretrained classifier from a checkpoint."""
        model = cls(input_size, dropout)
        checkpoint = __import__("torch").load(path, map_location=device)
        model.classifier.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        return model
