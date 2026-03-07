"""
Stage 3: MLP Classifier Training

Trains a 4-layer MLP binary classifier on concatenated hidden state features
to distinguish truthful from hallucinated text.

Usage:
    python -m src.training.train \
        --model_name llamabase7b \
        --data_path data/output/llamabase7b \
        --output_path results/llamabase7b
"""

import os
import argparse
import json
import datetime
import numpy as np
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score

from src.training.dataset import HallucinationDataset
from src.training.model import HallucinationClassifier, get_input_size


def setup_seed(seed):
    """Set random seeds for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def binary_eval(predictions, labels):
    """Compute binary classification accuracy."""
    return accuracy_score(labels, predictions)


def load_features(data_path, model_name, split="train"):
    """
    Load and prepare feature vectors for training.

    Concatenates last_token_mean and last_layer_mean features,
    then creates balanced (original, hallucinated) pairs.
    """
    hd_file = os.path.join(data_path, f"last_token_mean_{split}.json")
    hd3_file = os.path.join(data_path, f"last_mean_{split}.json")

    if not os.path.exists(hd_file) or not os.path.exists(hd3_file):
        raise FileNotFoundError(f"Feature files not found in {data_path} for split '{split}'")

    hd = json.load(open(hd_file, encoding='utf-8'))
    hd3 = json.load(open(hd3_file, encoding='utf-8'))

    halu_hd, right_hd = [], []
    halu_hd3, right_hd3 = [], []

    for hs, hs3 in zip(hd, hd3):
        halu_hd += hs["hallu"]
        halu_hd3 += hs3["hallu"]
        right_hd.append(hs["right"])
        right_hd3.append(hs3["right"])

    # Balance classes
    right_hd = right_hd[:len(halu_hd)]
    right_hd3 = right_hd3[:len(halu_hd)]

    # Create dataset entries with concatenated features
    data = []
    for i in range(len(halu_hd)):
        data.append({"hd": right_hd[i] + right_hd3[i], "label": 0})   # Original
        data.append({"hd": halu_hd[i] + halu_hd3[i], "label": 1})     # Hallucinated
    return data


def train(args):
    """Main training loop."""
    setup_seed(args.seed)

    # Create output directories
    checkpoint_dir = os.path.join(args.output_path, "checkpoints")
    os.makedirs(checkpoint_dir, exist_ok=True)

    # Load data
    print(f"Loading features for {args.model_name}...")
    train_data = load_features(args.data_path, args.model_name, "train")
    valid_data = load_features(args.data_path, args.model_name, "valid")
    test_data = load_features(args.data_path, args.model_name, "test")

    # Use train+valid for training, test for validation (following original paper)
    combined_train = train_data + valid_data

    train_dataset = HallucinationDataset(combined_train, split="train")
    valid_dataset = HallucinationDataset(test_data, split="valid")

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4
    )
    valid_loader = DataLoader(
        valid_dataset, batch_size=args.batch_size // 2, shuffle=False, num_workers=4
    )

    # Initialize model
    if args.input_size > 0:
        input_size = args.input_size
    else:
        input_size = get_input_size(args.model_name)

    print(f"Classifier input size: {input_size}")
    model = HallucinationClassifier(input_size, dropout=args.dropout)
    model.to(args.device)

    # Class-weighted loss
    n_samples = [len(train_dataset) - train_dataset.halu_num, train_dataset.halu_num]
    weights = [1 - (x / sum(n_samples)) for x in n_samples]
    weights = torch.FloatTensor(weights).to(args.device)
    loss_func = nn.CrossEntropyLoss(weight=weights).to(args.device)

    # Optimizer
    no_decay = ['bias', 'LayerNorm.bias', 'LayerNorm.weight']
    named_params = list(model.named_parameters())
    optimizer = torch.optim.Adam([
        {'params': [p for n, p in named_params if not any(nd in n for nd in no_decay)],
         'weight_decay': args.wd, 'lr': args.lr},
        {'params': [p for n, p in named_params if any(nd in n for nd in no_decay)],
         'weight_decay': 0.0, 'lr': args.lr}
    ])

    # Training loop
    best_acc = -1
    best_epoch = 0

    print(f"\n{'='*60}")
    print(f"Training {args.model_name} classifier for {args.train_epoch} epochs")
    print(f"{'='*60}\n")

    for epoch in range(1, args.train_epoch + 1):
        # --- Train ---
        model.train()
        train_loss = 0
        train_preds, train_labels = [], []

        for step, batch in enumerate(train_loader):
            inputs = batch["input"].to(args.device)
            labels = torch.LongTensor([k[0] for k in batch["y"].tolist()]).to(args.device)

            scores = model(inputs)
            _, preds = torch.max(scores, dim=1)

            train_preds.extend(preds.tolist())
            train_labels.extend(labels.tolist())

            loss = loss_func(scores, labels)
            train_loss += loss.item()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        train_acc = binary_eval(train_preds, train_labels)
        avg_train_loss = train_loss / len(train_loader)

        # --- Validate ---
        model.eval()
        valid_preds, valid_labels = [], []
        valid_loss = 0

        with torch.no_grad():
            for batch in valid_loader:
                inputs = batch["input"].to(args.device)
                labels = torch.LongTensor([k[0] for k in batch["y"].tolist()]).to(args.device)

                scores = model(inputs)
                _, preds = torch.max(scores, dim=1)

                valid_preds.extend(preds.tolist())
                valid_labels.extend(labels.tolist())
                valid_loss += loss_func(scores, labels).item()

        valid_acc = binary_eval(valid_preds, valid_labels)

        print(f"Epoch {epoch:2d}/{args.train_epoch} | "
              f"Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.4f} | "
              f"Valid Acc: {valid_acc:.4f}")

        # Save best model
        if valid_acc > best_acc:
            best_acc = valid_acc
            best_epoch = epoch
            torch.save({
                "model_state_dict": model.classifier.state_dict(),
                "valid_acc": valid_acc,
                "epoch": epoch
            }, os.path.join(checkpoint_dir, "best_model.pt"))

        # Save latest
        torch.save({
            "model_state_dict": model.classifier.state_dict(),
            "valid_acc": valid_acc,
            "epoch": epoch
        }, os.path.join(checkpoint_dir, "last_model.pt"))

    print(f"\n{'='*60}")
    print(f"Best accuracy: {best_acc:.4f} from epoch {best_epoch}")
    print(f"Model: {args.model_name}")
    print(f"{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train hallucination detection classifier")
    parser.add_argument("--model_name", type=str, default="llamabase7b")
    parser.add_argument("--data_path", type=str, default="data/output/llamabase7b")
    parser.add_argument("--output_path", type=str, default="results/llamabase7b")
    parser.add_argument("--input_size", type=int, default=0, help="Override auto-detected input size")
    parser.add_argument("--train_epoch", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--wd", type=float, default=1e-5)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if not torch.cuda.is_available() and "cuda" in args.device:
        print("CUDA not available, falling back to CPU")
        args.device = "cpu"

    train(args)
