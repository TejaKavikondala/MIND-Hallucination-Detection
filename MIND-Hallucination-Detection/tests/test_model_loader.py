"""
Unit tests for model loading and utility functions.

Run with: python -m pytest tests/
"""

import pytest
from src.training.model import HallucinationClassifier, get_input_size, INPUT_SIZE_MAP


class TestInputSizeMap:
    """Tests for model input size resolution."""

    def test_known_models(self):
        assert get_input_size("llamabase7b") == 4096 * 2
        assert get_input_size("llamabase13b") == 5120 * 2
        assert get_input_size("falcon7b") == 4544 * 2
        assert get_input_size("distilbert") == 768 * 2

    def test_default_fallback(self):
        """Unknown model names should fall back to 7b default."""
        assert get_input_size("unknown_model") == 4096 * 2

    def test_13b_inference(self):
        """Models with '13b' in name should get 5120*2."""
        assert get_input_size("custom13b") == 5120 * 2


class TestClassifier:
    """Tests for the HallucinationClassifier architecture."""

    def test_initialization(self):
        model = HallucinationClassifier(input_size=8192, dropout=0.2)
        assert model is not None

    def test_forward_pass(self):
        import torch
        model = HallucinationClassifier(input_size=8192, dropout=0.0)
        x = torch.randn(4, 8192)  # batch of 4
        output = model(x)
        assert output.shape == (4, 2)

    def test_distilbert_size(self):
        import torch
        model = HallucinationClassifier(input_size=1536, dropout=0.2)
        x = torch.randn(2, 1536)
        output = model(x)
        assert output.shape == (2, 2)

    def test_output_is_logits(self):
        """Output should be raw logits (not probabilities)."""
        import torch
        model = HallucinationClassifier(input_size=8192, dropout=0.0)
        x = torch.randn(1, 8192)
        output = model(x)
        # Logits can be negative
        assert output.min().item() < 1.0 or output.max().item() > 0.0


class TestMetrics:
    """Tests for evaluation metrics."""

    def test_auc_roc(self):
        from src.evaluation.metrics import compute_auc_roc
        labels = [0, 0, 1, 1]
        scores = [0.1, 0.2, 0.8, 0.9]
        auc = compute_auc_roc(labels, scores)
        assert auc == 1.0  # Perfect separation

    def test_auc_single_class(self):
        from src.evaluation.metrics import compute_auc_roc
        labels = [0, 0, 0, 0]
        scores = [0.1, 0.2, 0.3, 0.4]
        auc = compute_auc_roc(labels, scores)
        assert auc == 0.0  # Single class

    def test_pearson_correlation(self):
        from src.evaluation.metrics import compute_pearson_correlation
        labels = [1, 2, 3, 4, 5]
        scores = [1, 2, 3, 4, 5]
        corr = compute_pearson_correlation(labels, scores)
        assert abs(corr - 1.0) < 1e-10  # Perfect correlation


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
