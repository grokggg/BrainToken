"""Exercise the analysis and archive examples without weights or network access."""

from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

import braintoken as bt
from braintoken._model.network import patch_mask
from braintoken.registry import checkpoint_config, registry

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture(autouse=True)
def examples_path(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLES))


def test_relative_power_is_invariant_to_channel_scale_and_offset():
    from alpha_power import relative_spectrum

    t = np.arange(640) / 160
    values = np.stack([np.cos(2 * np.pi * f * t) for f in (10, 17)])[None, ...]
    freq, spectra = relative_spectrum(values, 160)
    _, transformed = relative_spectrum(values * np.array([5, 3])[:, None] + 12, 160)
    np.testing.assert_allclose(spectra, transformed, atol=1e-10)
    np.testing.assert_allclose(spectra.sum(1), 100)
    np.testing.assert_allclose(spectra[:, (freq >= 8) & (freq <= 13)].sum(1), 50)
    with pytest.raises(ValueError, match="nonzero"):
        relative_spectrum(np.zeros_like(values), 160)


def test_resting_analysis_pairs_people_before_comparing_conditions():
    from alpha_power import alpha_change, average_by_person

    freq = np.array([2, 8, 13, 30])
    subjects = np.array([2, 1, 2, 1, 2])
    labels = np.array([1, 1, 0, 0, 0])
    test = np.array([[0, 1, 2, 97], [0, 8, 5, 87], [0, 5, 2, 93], [0, 1, 2, 97], [0, 3, 2, 95]])
    people, values = average_by_person(test, subjects, labels)
    np.testing.assert_array_equal(people, [1, 2])
    np.testing.assert_allclose(alpha_change(freq, values), [10, -3])
    with pytest.raises(ValueError, match="Missing condition"):
        average_by_person(test[1:], subjects[1:], labels[1:])


def test_readout_split_keeps_each_participant_in_one_partition():
    from decoding import HOLDOUT, split_subjects

    with np.load(EXAMPLES / "data/resting_eeg.npz", allow_pickle=False) as data:
        subjects, labels = data["subjects"], data["labels"]
    train, test = split_subjects(subjects, HOLDOUT)
    assert (train.sum(), test.sum()) == (256, 64)
    assert set(subjects[train]).isdisjoint(subjects[test])
    assert set(subjects[test]) == set(HOLDOUT)
    for person in np.unique(subjects):
        np.testing.assert_array_equal(np.bincount(labels[subjects == person]), [4, 4])


def test_ridge_uses_training_statistics_only():
    from decoding import ridge_scores

    x = np.array([[-2.0, 1], [-1.0, 1], [1.0, 1], [2.0, 1]])
    labels = np.array([0, 0, 1, 1])
    z = np.array([[1.5, 1], [1e6, 1]])
    together = ridge_scores(x, labels, z)
    alone = ridge_scores(x, labels, z[:1])
    assert together[0] > 0
    np.testing.assert_allclose(alone, together[:1])


@pytest.mark.parametrize("name", bt.CHECKPOINTS)
def test_archive_keeps_time_axis_layout_and_units(tmp_path, name):
    from roundtrip import example, load_window, save_window

    # Only the model's input specification and device are needed for this I/O check.
    model = nn.Linear(1, 1)
    model.entries = {key: e for key, e in registry().items() if e.species == name}
    tokenizer = bt.Tokenizer(model, tmp_path, checkpoint_config(name))
    window, timestamps = example(tokenizer)
    mask = patch_mask(tokenizer.entry(window.entry), torch.from_numpy(window.mask))
    ids = torch.zeros((int(mask.sum()), 8), dtype=torch.long)
    tokens = tokenizer.from_ids(window.entry, ids, mask, checkpoint_sha256=tokenizer.sha256)
    path = tmp_path / "trial.npz"
    save_window(path, window, tokens, timestamps=timestamps)
    restored = load_window(path, tokenizer)
    assert torch.equal(restored.tokens.ids, ids)
    assert restored.tokens.checkpoint_sha256 == tokenizer.sha256
    assert restored.rows.tolist() == list(map(str, window.rows))
    np.testing.assert_array_equal(restored.mask, window.mask)
    np.testing.assert_array_equal(restored.units, window.physical_units)
    np.testing.assert_array_equal(restored.offset, window.physical_offset)
    np.testing.assert_array_equal(restored.scale, window.physical_scale)
    expected = timestamps if timestamps is not None else np.arange(window.n_time) / window.rate_hz
    np.testing.assert_allclose(restored.timestamps, expected)
