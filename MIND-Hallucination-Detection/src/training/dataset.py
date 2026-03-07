"""
PyTorch Dataset for hallucination detection training.

Loads hidden state feature vectors and binary labels for training
the MLP hallucination classifier.
"""

import torch
from torch.utils.data import Dataset

torch.manual_seed(0)


class HallucinationDataset(Dataset):
    """
    Dataset for hallucination detection classifier training.

    Each sample consists of a concatenated hidden state feature vector
    (last_token_mean + last_layer_mean) and a binary label
    (0 = truthful, 1 = hallucinated).
    """

    def __init__(self, data, split="train"):
        """
        Args:
            data: List of dicts with 'hd' (feature vector) and 'label' (0/1) keys
            split: Dataset split name for logging
        """
        self.all_data = []
        for _, entry in enumerate(data):
            self.all_data.append({
                "label": entry["label"],
                "hd": entry["hd"]
            })

        self.halu_num = len([d for d in self.all_data if d["label"]])
        self.non_halu_num = len(self.all_data) - self.halu_num
        print(f"{split} data: [non-hallu, hallu] = [{self.non_halu_num}, {self.halu_num}]")

    def __len__(self):
        return len(self.all_data)

    def __getitem__(self, idx):
        data = self.all_data[idx]
        return {
            "input": torch.tensor(data["hd"]),
            "y": torch.LongTensor([data["label"]]),
        }
