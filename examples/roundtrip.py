"""Save and reload tokens for one of four short example recordings.

Each file describes one sensor grid or one behavioral series. The archive
retains the observation mask and amplitude transform without storing the
original signal. Volumes have a separate spatial representation and are
covered by the fMRI notebook.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import braintoken as bt

DATA = Path(__file__).resolve().parent / "data"


@dataclass
class RestoredWindow:
    """Information needed to recover observed samples in their original units."""

    tokens: bt.Encoded
    mask: np.ndarray
    scale: np.ndarray
    offset: np.ndarray
    rows: np.ndarray
    units: np.ndarray
    row_offset: int
    total_rows: int
    rate_hz: float
    start_s: float
    n_time: int
    timestamps: np.ndarray

    def reconstruct(self, tokenizer: bt.Tokenizer) -> np.ndarray:
        """Decode and remove padding. Missing samples are set to NaN."""
        [decoded] = tokenizer.decode(self.tokens, masks=self.mask, tiled=True)
        values = decoded * self.scale + self.offset
        return np.where(self.mask, values, np.nan)[:, : len(self.rows), : self.n_time]


def save_window(path: Path, window: bt.Prepared, tokens: bt.Encoded, *, timestamps=None) -> None:
    """Store one prepared grid and its IDs in a portable NumPy archive."""
    if path.suffix != ".npz":
        raise ValueError("Use an .npz file")
    if window.entry != tokens.entry or window.physical_scale is None:
        raise ValueError("Provide a matching grid or behavior window and its tokens")
    if timestamps is None:
        timestamps = window.window_start_s + np.arange(window.n_time) / window.rate_hz
    if np.shape(timestamps) != (window.n_time,):
        raise ValueError("Provide one timestamp per requested time sample")
    path.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        path,
        entry=tokens.entry,
        checkpoint_sha256=tokens.checkpoint_sha256,
        ids=tokens.ids.cpu().numpy().astype(np.int16),
        token_mask=tokens.token_mask.cpu().numpy(),
        mask=window.mask,
        scale=window.physical_scale,
        offset=window.physical_offset,
        rows=np.asarray(window.rows, dtype=str),
        units=np.asarray(window.physical_units, dtype=str),
        row_offset=window.row_offset,
        total_rows=window.total_rows,
        start_s=window.window_start_s,
        rate_hz=window.rate_hz,
        n_time=window.n_time,
        timestamps=np.asarray(timestamps, dtype=np.float64),
    )


def load_window(path: Path, tokenizer: bt.Tokenizer) -> RestoredWindow:
    """Restore patch coordinates using the checkpoint recorded in the archive."""
    with np.load(path, allow_pickle=False) as data:
        tokens = tokenizer.from_ids(
            str(data["entry"]),
            data["ids"],
            data["token_mask"],
            checkpoint_sha256=str(data["checkpoint_sha256"]),
        )
        window = RestoredWindow(
            tokens=tokens,
            mask=data["mask"],
            scale=data["scale"],
            offset=data["offset"],
            rows=data["rows"],
            units=data["units"],
            row_offset=int(data["row_offset"]),
            total_rows=int(data["total_rows"]),
            start_s=float(data["start_s"]),
            rate_hz=float(data["rate_hz"]),
            n_time=int(data["n_time"]),
            timestamps=data["timestamps"],
        )
    entry = tokenizer.entry(tokens.entry)
    expected = (entry.in_channels, *entry.canvas)
    if window.mask.shape != expected or window.mask.dtype != np.bool_:
        raise ValueError("The observation mask does not match the expected grid")
    if window.scale.shape != (*expected[:2], 1) or window.offset.shape != window.scale.shape:
        raise ValueError("Invalid normalization arrays")
    if not 0 < window.n_time <= expected[-1] or window.timestamps.shape != (window.n_time,):
        raise ValueError("Invalid time axis")
    if not 0 < len(window.rows) <= expected[1] or window.units.shape != expected[:2]:
        raise ValueError("Invalid row or component metadata")
    return window


def example(tokenizer: bt.Tokenizer) -> tuple[bt.Prepared, np.ndarray | None]:
    """Prepare the bundled example for the selected checkpoint."""
    timestamps = None
    if tokenizer.species == "human":
        with np.load(DATA / "human_eeg.npz") as data:
            signal = data["eeg"]
            [window] = tokenizer.prepare(
                "human/eeg",
                signal,
                fs=float(data["fs"]),
                channel_names=data["channels"],
                n_time=signal.shape[1],
            )
    elif tokenizer.species == "monkey":
        with np.load(DATA / "monkey_motor.npz") as data:
            counts = data["counts"]
            bin_s = float(data["bin_s"])
            [window] = tokenizer.prepare(
                "monkey/spike",
                counts,
                fs=1 / bin_s,
                group="spike_count",
                channel_names=[f"E{i:02d}" for i in data["electrodes"]],
                bin_size_s=bin_s,
                n_time=counts.shape[1],
            )
    elif tokenizer.species == "mouse":
        with np.load(DATA / "mouse_imaging.npz") as data:
            timestamps = data["timestamps"]
            labels = [f"ROI {i}" for i in data["cells"]]
            groups = [
                bt.GroupSignal(group, data[name], float(data["fs"]), positions=labels)
                for group, name in [("dff", "dff"), ("event", "events")]
            ]
            [window] = tokenizer.prepare("mouse/calcium", groups=groups, n_time=len(timestamps))
    else:
        with np.load(DATA / "mouse_behavior.npz") as data:
            timestamps = data["speed_times"]
            [window] = tokenizer.prepare(
                "behavior/continuous",
                data["speed"],
                variable="running_speed",
                unit="cm/s",
                timestamps=timestamps,
                n_time=len(timestamps),
            )
    return window, timestamps


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", choices=bt.CHECKPOINTS)
    parser.add_argument("--device", default="auto", help="auto, cpu or a CUDA device")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="Destination token archive (.npz)")
    mode.add_argument("--restore", type=Path, help="Read a previously saved token archive")
    parser.add_argument("--signal", type=Path, help="Save the reconstructed measurements as .npy")
    args = parser.parse_args()
    tokenizer = bt.load(args.checkpoint, device=args.device)
    if args.output:
        window, times = example(tokenizer)
        [encoded] = tokenizer.encode(window)
        save_window(args.output, window, encoded, timestamps=times)
        print(f"Saved {args.output}")
        restored = load_window(args.output, tokenizer)
        if not encoded.ids.equal(restored.tokens.ids) or not np.array_equal(
            window.mask, restored.mask
        ):
            raise RuntimeError("Restored tokens or mask differ from the source")
    else:
        restored = load_window(args.restore, tokenizer)

    signal = restored.reconstruct(tokenizer)
    if np.isfinite(signal).sum() != restored.mask.sum():
        raise RuntimeError("Reconstruction lost observed samples")
    tokens = restored.tokens
    print(f"{tokens.entry} · {tokens.n_tokens:,} tokens · reconstructed shape {signal.shape}")
    if args.signal:
        args.signal.parent.mkdir(exist_ok=True, parents=True)
        np.save(args.signal, signal, allow_pickle=False)


if __name__ == "__main__":
    main()
