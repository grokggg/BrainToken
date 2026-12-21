"""Check offline resolution and reject malformed artifacts without a model download."""

import hashlib
import json
from pathlib import Path

import pytest
import torch

import braintoken as bt
from braintoken import loading
from braintoken.registry import checkpoint_config


def write_config(path, name="human"):
    path.mkdir(parents=True, exist_ok=True)
    config = checkpoint_config(name)
    (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    return config


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.delenv("BRAINTOKEN_WEIGHTS", raising=False)

    def reject_network(**kwargs):
        pytest.fail("A local operation attempted a Hub download")

    monkeypatch.setattr(loading, "snapshot_download", reject_network)


@pytest.mark.parametrize("name", bt.CHECKPOINTS)
def test_download_requests_only_one_checkpoint(monkeypatch, tmp_path, name):
    calls = []

    def download(**kwargs):
        calls.append(kwargs)
        return str(tmp_path)

    monkeypatch.setattr(loading, "snapshot_download", download)
    root, requested = loading._resolve(name, "pinned", tmp_path, True)
    assert root == tmp_path
    assert bt.REPO_IDS[name] == f"baai-brain/braintoken-1221-{name}"
    assert requested == name
    assert calls == [
        dict(
            repo_id=bt.REPO_IDS[name],
            revision="pinned",
            cache_dir=tmp_path,
            local_files_only=True,
            allow_patterns=["config.json", "model.safetensors"],
        )
    ]


def test_offline_root_and_direct_path(monkeypatch, tmp_path):
    monkeypatch.setenv("BRAINTOKEN_WEIGHTS", str(tmp_path / "models"))
    path, name = loading._resolve("human", None, None, False)
    assert path == tmp_path / "models" / "human" and name == "human"
    assert loading._resolve(tmp_path, None, None, False) == (tmp_path, None)
    assert loading._resolve(str(tmp_path), None, None, True) == (tmp_path, None)
    for source in (tmp_path, "human"):
        with pytest.raises(ValueError, match="revision"):
            bt.load(source, revision="main")


def test_missing_files_and_invalid_name(tmp_path):
    with pytest.raises(FileNotFoundError, match="checkpoint directory"):
        bt.load(tmp_path / "missing")
    with pytest.raises(FileNotFoundError, match="config.json"):
        bt.load(tmp_path)
    write_config(tmp_path)
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        bt.load(tmp_path)
    with pytest.raises(ValueError, match="Unknown checkpoint"):
        checkpoint_config("unknown")


def test_no_allocation_before_verification(tmp_path, monkeypatch):
    def reject_allocation(*args):
        pytest.fail("Unverified weights reached the network constructor")

    monkeypatch.setattr(loading, "_network", reject_allocation)
    config = write_config(tmp_path)
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        bt.load(tmp_path)
    # An edited digest in the downloaded configuration cannot authorize other weights.
    config["weights"]["sha256"] = hashlib.sha256(weights.read_bytes()).hexdigest()
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="Incompatible human"):
        bt.load(tmp_path)


def test_directory_must_match_requested_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setenv("BRAINTOKEN_WEIGHTS", str(tmp_path))
    write_config(tmp_path / "mouse", "monkey")
    with pytest.raises(ValueError, match="contains 'monkey'"):
        bt.load("mouse")


def test_invalid_configuration(tmp_path):
    for config in ([], {}, {"tokenizer": "unknown"}):
        (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid BrainToken"):
            bt.load(tmp_path)


def test_device_selection_precedes_resolution(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="CPU and CUDA"):
        bt.load("mouse", device="meta")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        bt.load("mouse", device="cuda")


def test_files_and_config_are_portable():
    for name in bt.CHECKPOINTS:
        config = checkpoint_config(name)
        path = Path(config["weights"]["file"])
        assert str(path) == path.name == "model.safetensors"
        assert len(bytes.fromhex(config["weights"]["sha256"])) == 32
        assert config["tokenizer"] == name
        assert config["model_type"] == "braintoken"
        assert all(key.startswith(name + "/") for key in config["inputs"])
