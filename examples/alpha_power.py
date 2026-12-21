"""Compare resting EEG spectra before and after tokenization.

These helpers use complete, patch-aligned windows from resting_eeg.npz.
See 08_alpha_power.ipynb for the analysis and the figure.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.signal import welch

import braintoken as bt


def encode_trials(
    tokenizer: bt.Tokenizer, eeg: np.ndarray, channels: list[str], fs: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return integer IDs and one shared patch mask for this complete grid."""
    entry = tokenizer.entry("human/eeg")
    if eeg.ndim != 3 or not len(eeg) or len(channels) != eeg.shape[1]:
        raise ValueError("Expected trials × channels × samples")
    n_channels, n_time = eeg.shape[1:]
    for n, limit, step in zip((n_channels, n_time), entry.canvas, entry.patch, strict=True):
        if not 0 < n <= limit or n % step:
            raise ValueError("This example uses complete patches within a single window")
    if not np.isfinite(eeg).all():
        raise ValueError("This example requires complete EEG trials")
    mask = None
    indices = []
    for trial in eeg:
        [window] = tokenizer.prepare(
            "human/eeg", trial, fs=fs, channel_names=channels, n_time=n_time
        )
        if window.rate_hz != fs or window.rows != channels:
            raise ValueError("The example requires the original sample rate and channel order")
        if not window.mask[0, :n_channels, :n_time].all():
            raise ValueError("At least one channel or sample is missing")
        [tokens] = tokenizer.encode(window)
        current = tokens.token_mask.cpu().numpy()
        if mask is None:
            mask = current
        elif not np.array_equal(mask, current):
            raise ValueError("This example expects the same patch layout in every trial")
        indices.append(tokens.ids.cpu().numpy().astype(np.int16))
    return np.stack(indices), mask


def decode_electrodes(
    tokenizer: bt.Tokenizer,
    ids: np.ndarray,
    token_mask: np.ndarray,
    checksum: str,
    electrodes: list[int],
    n_time: int,
    *,
    progress: Callable[[int], None] | None = None,
) -> np.ndarray:
    """Reconstruct selected channels without passing waveform statistics to the decoder."""
    if ids.ndim != 3 or not len(ids) or not electrodes or min(electrodes) < 0 or n_time <= 0:
        raise ValueError("Provide a batch of IDs, channel indices and the sample count")
    trials = []
    for i, trial in enumerate(ids, start=1):
        tokens = tokenizer.from_ids("human/eeg", trial, token_mask, checkpoint_sha256=checksum)
        observed = tokenizer.cell_mask(tokens)[0, electrodes, :n_time]
        if observed.shape[1] != n_time or not observed.all():
            raise ValueError("Requested electrodes and times must lie inside observed patches")
        [decoded] = tokenizer.decode(tokens, tiled=True)
        trials.append(decoded[0, electrodes, :n_time].copy())
        if progress is not None:
            progress(i)
    return np.stack(trials)


def relative_spectrum(trials: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Percentage of 2–30 Hz power in each Fourier bin, averaged across electrodes."""
    if trials.ndim != 3 or trials.shape[1] == 0 or fs < 60 or trials.shape[-1] < 2 * fs:
        raise ValueError(
            "Expected trials × channels × samples, at least 2 seconds at 60 Hz or more"
        )
    segment = round(2 * fs)
    frequency, power = welch(
        trials.astype(np.float64),
        fs=fs,
        window="hann",
        nperseg=segment,
        noverlap=segment // 2,
        detrend="constant",
        axis=-1,
    )
    band = (frequency >= 2) & (frequency <= 30)
    power = power[..., band]
    total = power.sum(axis=-1, keepdims=True)
    if not np.isfinite(total).all() or np.any(total <= 0):
        raise ValueError("Each channel needs finite, nonzero power between 2 and 30 Hz")
    return frequency[band], (100 * power / total).mean(axis=1)


def average_by_person(
    spectra: np.ndarray, subjects: np.ndarray, labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Average repeated windows within person and condition before comparing people."""
    if spectra.ndim != 2 or subjects.shape != (len(spectra),) or labels.shape != subjects.shape:
        raise ValueError("Expected one subject and one condition for each spectrum")
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Expected eyes open (0) and eyes closed (1)")
    people = np.unique(subjects)
    result = np.empty((len(people), 2, spectra.shape[1]))
    for i, person in enumerate(people):
        for condition in (0, 1):
            selected = (subjects == person) & (labels == condition)
            if not selected.any():
                raise ValueError(f"Missing condition {condition} for participant {person}")
            result[i, condition] = spectra[selected].mean(axis=0)
    return people, result


def alpha_change(frequency: np.ndarray, spectra: np.ndarray) -> np.ndarray:
    """Closed minus open in percentage points of relative 8–13 Hz power."""
    if spectra.ndim != 3 or spectra.shape[1:] != (2, len(frequency)):
        raise ValueError("Expected people × two conditions × frequencies")
    alpha = (frequency >= 8) & (frequency <= 13)
    if not alpha.any():
        raise ValueError("No alpha frequencies in the supplied spectrum")
    power = spectra[:, :, alpha].sum(axis=-1)
    return power[:, 1] - power[:, 0]


def plot_comparison(frequency: np.ndarray, recorded: np.ndarray, decoded: np.ndarray):
    """Plot cohort spectra and the paired, participant-level differences."""
    import matplotlib.pyplot as plt

    if recorded.shape != decoded.shape:
        raise ValueError("Both sets of spectra must cover the same people and frequencies")
    x, y = (alpha_change(frequency, arr) for arr in (recorded, decoded))
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(11.4, 4.45), gridspec_kw={"width_ratios": [1.5, 1]}, layout="constrained"
    )
    left.axvspan(8, 13, color="#E8F1FA", lw=0)
    for i, (color, condition) in enumerate([("#275193", "Open"), ("#028773", "Closed")]):
        left.plot(
            frequency, recorded[:, i].mean(0), lw=2.3, color=color, label=f"{condition} · recorded"
        )
        left.plot(
            frequency,
            decoded[:, i].mean(0),
            color=color,
            lw=1.85,
            linestyle=(0, (3, 1.65)),
            label=f"{condition} · decoded",
        )
    left.set(xlabel="Frequency (Hz)", ylabel="Relative power (% per 0.5 Hz bin)", xlim=(2, 30))
    left.set_ylim(bottom=0)
    left.set_title("Occipital EEG  ·  O1 and O2")
    left.legend(loc="upper right", fontsize=9.5, labelspacing=0.6)
    left.text(
        10.5,
        0.96,
        "8–13 Hz",
        color="#39557D",
        ha="center",
        va="top",
        transform=left.get_xaxis_transform(),
        fontsize=9.5,
    )
    lo, hi = min(x.min(), y.min(), 0), max(x.max(), y.max(), 0)
    pad = max(0.06 * (hi - lo), 0.5)
    extent = (lo - pad, hi + pad)
    right.set(
        xlim=extent,
        ylim=extent,
        xlabel="Recorded (percentage points)",
        ylabel="Decoded (percentage points)",
    )
    right.set_aspect("equal", adjustable="box")
    right.set_title("Alpha power  ·  closed − open")
    right.plot(extent, extent, ls="--", color="#8394AD", lw=1.15)
    right.axhline(0, color="#B3BFCE", lw=0.85)
    right.axvline(0, color="#B3BFCE", lw=0.85)
    right.scatter(x, y, s=46, c="#2158AC", edgecolor="white", lw=0.75, alpha=0.84, zorder=3)
    right.text(
        0.045,
        0.945,
        f"{len(x)} participants",
        va="top",
        transform=right.transAxes,
        color="#40536B",
        fontsize=10,
    )
    return fig
