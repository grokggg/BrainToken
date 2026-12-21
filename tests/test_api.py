"""Token geometry and observable API behavior with no checkpoint download."""

from dataclasses import replace
from importlib.resources import files

import numpy as np
import pytest
import torch
from torch import nn

import braintoken as bt
from braintoken._model.attention import Layout
from braintoken._model.network import patch_mask
from braintoken._model.quantization import Quantizer
from braintoken.registry import checkpoint_config, registry
from braintoken.selftest import _canvas_hash, reference_inputs


@pytest.fixture
def tokenizer(tmp_path):
    # Only entry metadata and a CPU device are needed for the following checks.
    model = nn.Linear(1, 1)
    model.entries = {k: e for k, e in registry().items() if e.species == "human"}
    return bt.Tokenizer(model, tmp_path, checkpoint_config("human"))


def restored(tokenizer):
    observed = torch.zeros(tokenizer.window_tokens("human/eeg"), dtype=torch.bool)
    observed[[2, 480, 481]] = True
    ids = np.arange(24).reshape(3, 8).astype(np.int16)
    return tokenizer.from_ids("human/eeg", ids, observed, checkpoint_sha256=tokenizer.sha256)


def test_sparse_dense_round_trip(tokenizer):
    enc = restored(tokenizer)
    assert enc.n_tokens == 3 and enc.prequant is None
    assert enc.coordinates.tolist() == [[0, 2], [1, 0], [1, 1]]
    dense = enc.dense_ids()
    assert dense.shape == (8, 32, 480)
    assert (dense[:, 0, 0] == -1).all()
    assert torch.equal(dense.flatten(1)[:, enc.token_mask].T, enc.ids)
    sample_mask = torch.from_numpy(tokenizer.cell_mask(enc))
    assert int(sample_mask.sum()) == 3 * 8 * 8
    assert torch.equal(patch_mask(tokenizer.entry(enc.entry), sample_mask), enc.token_mask)


@pytest.mark.parametrize("key", registry())
def test_mask_geometry(key):
    entry = bt.get_entry(key)
    mask = torch.zeros((entry.in_channels, *entry.canvas), dtype=torch.bool)
    mask.flatten()[0] = mask.flatten()[-1] = True
    cells = patch_mask(entry, mask)
    assert cells.shape == (entry.max_tokens,)
    assert cells.nonzero().flatten().tolist() == [0, entry.max_tokens - 1]


@pytest.mark.parametrize(
    ("ids", "error"),
    [
        (torch.zeros(3, 8), TypeError),
        (torch.zeros(3, 8, dtype=torch.int8), TypeError),
        (torch.full((3, 8), 4096), ValueError),
        (torch.full((3, 8), -1), ValueError),
        (torch.ones(0, 8, dtype=torch.int64), ValueError),
        (torch.ones(3, 7, dtype=torch.int64), ValueError),
        (torch.ones(4, 8, dtype=torch.int64), ValueError),
    ],
)
def test_reject_invalid_ids(tokenizer, ids, error):
    enc = restored(tokenizer)
    with pytest.raises(error):
        tokenizer.from_ids(enc.entry, ids, enc.token_mask, checkpoint_sha256=tokenizer.sha256)


def test_reject_mismatched_checkpoint_and_masks(tokenizer):
    enc = restored(tokenizer)
    with pytest.raises(ValueError, match="different checkpoint"):
        tokenizer.from_ids(enc.entry, enc.ids, enc.token_mask, checkpoint_sha256="0" * 64)
    for mask in (enc.token_mask.int(), enc.token_mask[None], enc.token_mask[:-1]):
        with pytest.raises(ValueError, match="token mask"):
            tokenizer.from_ids(enc.entry, enc.ids, mask, checkpoint_sha256=tokenizer.sha256)
    with pytest.raises(ValueError, match="Incompatible"):
        tokenizer.decoder_features(replace(enc, checkpoint_sha256="0" * 64))
    with pytest.raises(ValueError, match="Incompatible"):
        tokenizer.cell_mask(replace(enc, grid=(480, 32)))
    with pytest.raises(ValueError, match="stage="):
        tokenizer.decoder_features(enc, stage="unknown")
    with pytest.raises(ValueError, match="one observation mask"):
        tokenizer.decode(enc, masks=[])
    with pytest.raises(ValueError, match="Boolean observation mask"):
        tokenizer.decode(enc, masks=enc.token_mask)
    invalid = tokenizer.cell_mask(enc)
    invalid[0, 0, 0] = True
    with pytest.raises(ValueError, match="without token IDs"):
        tokenizer.decode(enc, masks=invalid)


def test_batch_validation(tokenizer):
    enc = restored(tokenizer)
    with pytest.raises(ValueError, match="at least one"):
        tokenizer.encode([])
    with pytest.raises(TypeError, match="Prepared"):
        tokenizer.encode([enc])
    with pytest.raises(ValueError, match="one input type"):
        tokenizer.decode([enc, replace(enc, entry="human/meg")])
    with pytest.raises(KeyError, match="unavailable"):
        tokenizer.entry("mouse/eeg")
    with pytest.raises(KeyError, match="Unknown input"):
        bt.get_entry("human/unknown")


def test_quantizer_recovers_its_vectors():
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(9)
        book = Quantizer()
        ids = torch.randint(bt.CODEBOOK_SIZE, (32, bt.N_CODEBOOKS))
        values = book.decode(ids)
        assert values.shape == (32, bt.N_CODEBOOKS * bt.CODE_DIM)
        assert torch.equal(ids, book.encode(values))
        norms = values.reshape(32, 8, 8).norm(dim=-1)
        torch.testing.assert_close(norms, torch.ones_like(norms))


def test_padded_attention_keeps_sequences_independent():
    generator = torch.Generator().manual_seed(4)
    parts = [torch.randn(n, 16, 64, generator=generator) for n in (3, 5)]
    flat = torch.cat(parts)
    layout = Layout.from_lengths([3, 5], flat.device)
    together = layout.attend(flat, flat, flat)
    for x, y in zip(parts, together.split([3, 5]), strict=True):
        single = Layout.from_lengths([len(x)], x.device)
        torch.testing.assert_close(single.attend(x, x, x), y)


def test_precision_context_is_exception_safe():
    before = torch.get_float32_matmul_precision()
    with pytest.raises(RuntimeError, match="intentional"):
        with bt.strict_fp32(), bt.strict_fp32():
            raise RuntimeError("intentional")
    assert torch.get_float32_matmul_precision() == before


def test_reference_preprocessing(tmp_path):
    path = files("braintoken").joinpath("configs", "reference.npz")
    with path.open("rb") as stream, np.load(stream, allow_pickle=False) as data:
        for key, args in reference_inputs().items():
            entry = bt.get_entry(key)
            name = entry.species
            model = nn.Linear(1, 1)
            model.entries = {key: entry}
            tokenizer = bt.Tokenizer(model, tmp_path, checkpoint_config(name))
            [window] = tokenizer.prepare(key, **args)
            assert _canvas_hash(window) == str(data[name + "_canvas"])
            cells = patch_mask(entry, torch.from_numpy(window.mask))
            assert data[name + "_ids"].shape == (int(cells.sum()), bt.N_CODEBOOKS)
