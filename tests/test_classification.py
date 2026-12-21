"""Exercise the supervised head with small local windows and frozen patch vectors."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from torch.utils.data import default_collate

import braintoken as bt
from braintoken.classification import ClassificationHead, window_features


def example(key="human/eeg", n_rows=9, samples=17):
    entry = bt.get_entry(key)
    x = np.random.default_rng(15).normal(size=(n_rows, samples)).astype(np.float32)
    if key == "behavior/continuous":
        window = bt.prepare_behavior(
            entry, "running_speed", x[0], fs=30, unit="cm/s", n_time=samples
        )
    else:
        group, rate = {
            "human/eeg": ("eeg", 160),
            "mouse/calcium": ("dff", 10),
            "monkey/spike": ("spike_count", 30),
        }[key]
        if group == "spike_count":
            x = np.abs(x).round()
        [window] = bt.prepare_grid(entry, bt.GroupSignal(group, x, rate), n_time=samples)
    grid = entry.token_grid
    mask = torch.zeros(grid, dtype=torch.bool)
    r, t = entry.patch
    mask[: (n_rows + r - 1) // r, : (samples + t - 1) // t] = True
    coords = mask.nonzero()
    ids = torch.zeros(len(coords), 8, dtype=torch.long)
    tokens = bt.Encoded(key, ids, mask.flatten(), grid, coords, None, "test")
    hidden = torch.randn(len(coords), 1024, requires_grad=True)
    return window, tokens, hidden


@pytest.mark.parametrize(
    "key,rows,samples,classes",
    [
        ("human/eeg", 9, 17, 2),
        ("monkey/spike", 11, 12, 3),
        ("mouse/calcium", 3, 6, 2),
        ("behavior/continuous", 1, 8, 4),
    ],
)
def test_classification_forward_and_training(key, rows, samples, classes):
    window, tokens, hidden = example(key, rows, samples)
    features = window_features(window, tokens, hidden, coords={window.rows[0]: (1, 2, 3)})
    assert features["known"].sum() == 1
    torch.testing.assert_close(features["patches"].flatten(0, 1), hidden)
    batch = default_collate([features] * 2)
    head = ClassificationHead(key, rows, classes, shared_rows=key == "human/eeg")
    head.eval()
    logits = head(batch)
    assert logits.shape == ((2,) if classes == 2 else (2, classes))
    torch.testing.assert_close(logits[0], logits[1])
    torch.testing.assert_close(head(batch), logits)
    head.train()
    train_logits = head(batch)
    train_logits.square().mean().backward()
    assert hidden.grad is None
    for parameter in (head.proj.weight, head.gru.weight_ih_l0, head.out.weight):
        assert torch.isfinite(parameter.grad).all()


def test_classification_rejects_misaligned_features():
    window, tokens, hidden = example()
    with pytest.raises(ValueError, match="complete grid"):
        window_features(window, replace(tokens, coordinates=tokens.coordinates.flip(0)), hidden)
    with pytest.raises(ValueError, match="vector per token"):
        window_features(window, tokens, hidden[:-1])
    with pytest.raises(ValueError, match="one row block"):
        window_features(replace(window, row_offset=8), tokens, hidden)
    with pytest.raises(ValueError, match="corresponding tokens"):
        window_features(window, replace(tokens, entry="mouse/calcium"), hidden)
    batch = default_collate([window_features(window, tokens, hidden)])
    with pytest.raises(ValueError, match="row blocks"):
        ClassificationHead("human/eeg", 1, 2)(batch)
    with pytest.raises(ValueError, match="at least two"):
        ClassificationHead("human/eeg", 9, 1)
    with pytest.raises(ValueError, match="time-series"):
        ClassificationHead("human/fmri_dynamic", 1, 2)
