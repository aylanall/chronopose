"""Unit tests for the standalone SCRUM-41 GRU model."""
import numpy as np
import pytest
import torch

from src.models.gru import SkeletonGRU, classification_metrics, load_gru_checkpoint, predict_sequence


def test_gru_returns_four_logits_per_sequence():
    model = SkeletonGRU(input_size=51, hidden_size=32, num_layers=2, num_classes=4, dropout=0.1)
    logits = model(torch.zeros(5, 30, 51))
    assert tuple(logits.shape) == (5, 4)


def test_gru_rejects_wrong_feature_count():
    model = SkeletonGRU()
    with pytest.raises(ValueError, match="features per timestep"):
        model(torch.zeros(2, 30, 50))


def test_gru_rejects_wrong_rank():
    model = SkeletonGRU()
    with pytest.raises(ValueError, match="3 dimensions"):
        model(torch.zeros(30, 51))


def test_predict_sequence_returns_probabilities():
    names = ["stand", "walk", "fall", "lie"]
    model = SkeletonGRU()
    probabilities = predict_sequence(model, np.zeros((30, 51), dtype=np.float32), names)
    assert list(probabilities) == names
    assert all(0.0 <= value <= 1.0 for value in probabilities.values())
    assert sum(probabilities.values()) == pytest.approx(1.0, abs=1e-5)


def test_macro_f1_and_confusion_matrix():
    result = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1], ["stand", "walk"])
    assert result["accuracy"] == pytest.approx(0.75)
    assert result["macro_f1"] == pytest.approx((2 / 3 + 0.8) / 2)
    assert result["confusion_matrix"] == [[1, 1], [0, 2]]


def test_weights_only_checkpoint_roundtrip(tmp_path):
    model = SkeletonGRU()
    path = tmp_path / "model.pt"
    torch.save({"model_state_dict": model.state_dict(), "config": {},
                "classes": ["stand", "walk", "fall", "lie"]}, path)
    restored, checkpoint = load_gru_checkpoint(path)
    assert checkpoint["classes"] == ["stand", "walk", "fall", "lie"]
    assert all(torch.equal(value, restored.state_dict()[key]) for key, value in model.state_dict().items())
