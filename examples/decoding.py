"""Train a small EEG readout on frozen BrainToken features.

Run from a checkout with the example data. The two heads share the same
participant split. The tokenizer is used only during feature extraction.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import braintoken as bt

DEFAULT_DATA = Path(__file__).resolve().parent / "data" / "resting_eeg.npz"
HOLDOUT = tuple(range(33, 41))


def split_subjects(subjects: np.ndarray, holdout: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Assign every window from the same participant to the same split."""
    if not set(holdout).issubset(np.unique(subjects)):
        raise ValueError("Each requested participant must be present in the dataset")
    test = np.isin(subjects, holdout)
    if not test.any() or test.all():
        raise ValueError("Both training and held-out participants are required")
    return ~test, test


def extract(
    tokenizer: bt.Tokenizer,
    eeg: np.ndarray,
    channels: list[str],
    fs: float,
) -> np.ndarray:
    """Return [windows, time patches, channel groups, 1024] on a complete grid.

    This example uses fixed-length recordings in identical channel order.
    Missing patches require a separate mask when creating a dense feature grid.
    """
    entry = tokenizer.entry("human/eeg")
    if eeg.ndim != 3 or eeg.shape[1] != len(channels) or not len(eeg):
        raise ValueError("Expected EEG of shape [windows, channels, samples]")
    if eeg.shape[1] > entry.canvas[0] or eeg.shape[2] > entry.canvas[1]:
        raise ValueError("Use one canvas per window for this example")
    if not np.isfinite(eeg).all():
        raise ValueError("This example requires complete recordings")
    if not entry.supported_rate_hz[0] <= fs <= entry.supported_rate_hz[1]:
        raise ValueError("Use a supported native rate for this example")
    rows, samples = eeg.shape[1:]
    width, step = entry.patch
    groups = (rows + width - 1) // width
    frames = (samples + step - 1) // step
    result = []
    for signal in eeg:
        [window] = tokenizer.prepare(
            "human/eeg", signal, fs=fs, channel_names=channels, n_time=samples
        )
        [tokens] = tokenizer.encode(window)
        [features] = tokenizer.decoder_features(tokens)
        if tokens.n_tokens != groups * frames:
            raise ValueError("A patch is missing from the example grid")
        grid = features.cpu().numpy().reshape(groups, frames, -1)
        result.append(grid.transpose(1, 0, 2))
    return np.stack(result)


def summarize(grid: np.ndarray, token_rate: float) -> np.ndarray:
    """Log power ratio of fast to slow changes in each decoder feature.

    At 160 Hz the EEG patches arrive 20 times per second. These frequencies
    describe variation in model features. Raw EEG has a different sample rate.
    """
    if grid.ndim != 4 or grid.shape[1] < 2 or token_rate < 20:
        raise ValueError("Use a sequence of feature grids with a token rate of at least 20 Hz")
    frequency = np.fft.rfftfreq(grid.shape[1], d=1 / token_rate)
    fast = (frequency >= 8) & (frequency <= 10)
    slow = (frequency >= 0.75) & (frequency < 8)
    if not fast.any() or not slow.any():
        raise ValueError("The sequence is too short to resolve both frequency bands")

    # Use small blocks to keep the complex spectrum out of memory between batches.
    output = []
    for i in range(0, len(grid), 16):
        power = np.abs(np.fft.rfft(grid[i : i + 16], axis=1)) ** 2
        upper = power[:, fast].mean(axis=(1, 2))
        lower = power[:, slow].mean(axis=(1, 2))
        output.append(np.log(np.maximum(upper, 1e-8)) - np.log(np.maximum(lower, 1e-8)))
    return np.concatenate(output)


def ridge_scores(
    train: np.ndarray, labels: np.ndarray, test: np.ndarray, penalty: float = 1.0
) -> np.ndarray:
    """Fit a binary ridge classifier in sample space. Positive scores favor class 1."""
    if penalty <= 0 or set(np.unique(labels)) != {0, 1}:
        raise ValueError("Use a positive penalty and both binary classes")
    train = train.astype(np.float64)
    center = train.mean(0)
    scale = np.maximum(train.std(0), 1e-6)
    x = (train - center) / scale
    z = (test - center) / scale
    target = 2.0 * labels - 1.0
    bias = target.mean()
    gram = x @ x.T / x.shape[1]
    dual = np.linalg.solve(gram + penalty * np.eye(len(x)), target - bias)
    return (z @ x.T / x.shape[1]) @ dual + bias


class TemporalReadout(nn.Module):
    """Project each channel group and read the sequence with a small GRU."""

    def __init__(self, groups: int, dim: int, hidden: int = 32):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 16), nn.GELU())
        self.gru = nn.GRU(16 * groups, hidden, batch_first=True)
        self.output = nn.Linear(hidden, 1)

    def forward(self, grid: torch.Tensor) -> torch.Tensor:
        sequence = self.project(grid).flatten(2)
        states, _ = self.gru(sequence)
        return self.output(states.mean(dim=1)).squeeze(-1)


def gru_scores(
    train: np.ndarray, labels: np.ndarray, test: np.ndarray, *, epochs: int = 20, seed: int = 17
) -> np.ndarray:
    """Train only the readout on CPU. The tokenizer is outside the computation graph."""
    if epochs < 1:
        raise ValueError("epochs must be positive")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        head = TemporalReadout(*train.shape[2:])
        optimizer = torch.optim.AdamW(head.parameters(), lr=0.002)
        x = torch.as_tensor(train, dtype=torch.float32)
        y = torch.as_tensor(labels, dtype=torch.float32)
        for _ in range(epochs):
            optimizer.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(head(x), y)
            loss.backward()
            optimizer.step()
        head.eval()
        with torch.no_grad():
            return head(torch.as_tensor(test, dtype=torch.float32)).numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--device", default="auto", help="auto, cpu or a CUDA device")
    parser.add_argument("--head", choices=["ridge", "gru", "both"], default="ridge")
    parser.add_argument("--output", type=Path, help="Optional NPZ file for predictions and labels")
    args = parser.parse_args()
    with np.load(args.data, allow_pickle=False) as data:
        labels, subjects = data["labels"], data["subjects"]
        train, test = split_subjects(subjects, HOLDOUT)
        start_s = data["start_s"]
        fs = float(data["fs"])
        tokenizer = bt.load("human", device=args.device)
        features = extract(tokenizer, data["eeg"], data["channels"].tolist(), fs)

    results = {}
    if args.head in ("ridge", "both"):
        summary = summarize(features, fs / tokenizer.entry("human/eeg").patch[-1])
        results["ridge"] = ridge_scores(summary[train], labels[train], summary[test])
    if args.head in ("gru", "both"):
        results["gru"] = gru_scores(features[train], labels[train], features[test])
    for name, scores in results.items():
        correct = int(np.sum((scores > 0) == labels[test]))
        print(f"{name} · {correct}/{test.sum()} held-out windows classified correctly")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            args.output,
            subjects=subjects[test],
            labels=labels[test],
            start_s=start_s[test],
            **results,
        )


if __name__ == "__main__":
    main()
