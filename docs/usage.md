# Using BrainToken in Python

[Quickstart](../README.md#quickstart) · [Input conventions](inputs.md) · [Worked examples](../examples/README.md)

## Installation

Use Python 3.10 or later. For CUDA inference, install the PyTorch build appropriate for the GPU environment before installing the package. The inference library uses PyTorch, NumPy, SciPy, Safetensors and Hugging Face Hub.

From a checkout, install `python -m pip install .` for inference or `python -m pip install -e ".[examples]"` to run the notebooks. To install directly from GitHub, run the following command.

```bash
python -m pip install "git+https://github.com/BAAI-Brain-Inspired-Group/braintoken.git"
```

## Loading a model

```python
import braintoken as bt

tokenizer = bt.load("human", device="auto")
print(tokenizer.entries)
print(tokenizer.sha256)
```

Choose `human`, `monkey`, `mouse` or `behavior`. The mapping `bt.REPO_IDS` gives the repository ID for each name. The first call retrieves only the selected model’s configuration and weights from [Hugging Face](https://huggingface.co/collections/baai-brain/braintoken-1221-6b267adf9fb1ac3abf066658). If the repository requires authentication, sign in with an account that has access before loading by name.

| Argument | Meaning |
| --- | --- |
| `source` | A checkpoint name or a directory containing `config.json` and `model.safetensors` |
| `device` | Defaults to `"cpu"`. Use `"auto"` to choose CUDA when available or specify a device such as `"cuda:0"`. |
| `revision` | Hub commit, tag or branch for a named checkpoint. Use a commit hash for reproducibility. |
| `cache_dir` | Optional location for the Hugging Face cache |
| `local_files_only` | Set to `True` to resolve a named model entirely from cache |

Each library version includes the expected input definitions and model digest. A configuration mismatch or failed SHA-256 check stops loading before the model is allocated on the GPU. Keep the model and package revisions together.

## Offline use

If a model is already in your Hub cache, use `bt.load("human", local_files_only=True)`. To prepare a directory for a separate offline machine, download the desired checkpoint with the Hugging Face CLI.

```bash
hf download baai-brain/braintoken-1221-human --local-dir ./weights/human
(cd weights/human && sha256sum -c SHA256SUMS)
```

Then load the directory directly.

```python
import braintoken as bt

tokenizer = bt.load("./weights/human", device="auto")
```

Alternatively, set `BRAINTOKEN_WEIGHTS` to the directory **containing** the checkpoint folders. This lets you run the unmodified notebooks against local files.

```bash
export BRAINTOKEN_WEIGHTS="$PWD/weights"
python -m braintoken.selftest human
```

A direct path takes precedence over the environment variable. To select a Hub revision by name, unset `BRAINTOKEN_WEIGHTS` first. To download and verify the entire collection, run the following commands from the same directory.

```bash
for name in human monkey mouse behavior; do
    hf download "baai-brain/braintoken-1221-$name" --local-dir "./weights/$name"
    (cd "weights/$name" && sha256sum -c SHA256SUMS)
done
```

## From a recording to tokens

`tokenizer.prepare` returns a list of `Prepared` windows. Each call selects a single time interval. If the channel count exceeds the maximum number of rows, the result contains multiple blocks on the same time axis.

The following example runs from the repository root. Each signal retains the sample rate and acquisition order of the recording.

```python
import numpy as np
import braintoken as bt

tokenizer = bt.load("human", device="auto")
with np.load("examples/data/human_eeg.npz") as data:
    signal = data["eeg"]
    channels = data["channels"].tolist()
    fs = float(data["fs"])

windows = tokenizer.prepare(
    "human/eeg", signal, fs=fs, channel_names=channels, n_time=signal.shape[1]
)
encoded = tokenizer.encode(windows)
window, tokens = windows[0], encoded[0]
print(tokens.n_tokens, tokens.grid)  # 1328 (32, 480)
```

`encode` accepts a single prepared window or a sequence of windows of the same input type. It returns a list in input order. Each window has its own normalization parameters. Encoding processes windows independently.

| Attribute of `Encoded` | Contents |
| --- | --- |
| `ids` | Signed integer tensor `[N, 8]`. Each ID is in the inclusive range 0–4,095. |
| `token_mask` | Flattened Boolean mask of the full patch grid |
| `grid` | Dimensions of the full grid, including unobserved cells |
| `coordinates` | `[N, axes]` integer positions of observed patches in row-major order |
| `prequant` | `[N, 64]` encoder vectors before quantization. Absent after restoring from IDs. |
| `checkpoint_sha256` | Digest that identifies the codebooks and model parameters |

`tokens.dense_ids()` returns `[8, *grid]` with `-1` for unobserved patches. IDs are categorical. For distances or similarities, look up vectors with `tokenizer.codebook_vectors(tokens.ids)`, which returns a tensor of shape `[N, 64]`. The full set of normalized codebooks has shape `[8, 4096, 8]` and is available from `tokenizer.codebooks()`.

## Masks and padding

The **sample mask** (`window.mask`) tracks observed measurements before tokenization. A gap in one component can coexist with valid measurements in another. The **token mask** (`tokens.token_mask`) tracks patches containing at least one observed value. Only wholly missing patches drop out of the sequence.

```python
[normalized] = tokenizer.decode(tokens, masks=window, tiled=True)
values = window.to_physical(normalized)
recorded_rows = values[0, : len(window.rows), : window.n_time]
observed = window.mask[0, : len(window.rows), : window.n_time]
waveform = np.where(observed, recorded_rows, np.nan)
```

Both `decode` and `to_physical` fill masked values with zero. Use the sample mask to exclude them from statistics. Without `masks`, the decoder fills all positions in each observed patch. For fMRI, `decode` returns standardized values and `to_physical` is unavailable.

## Decoder features

```python
[features] = tokenizer.decoder_features(tokens)
[projected] = tokenizer.decoder_features(tokens, stage="post")
assert features.shape == projected.shape == (tokens.n_tokens, 1024)
```

The default features are the decoder Transformer outputs after normalization. The `"post"` stage returns projected code vectors before the decoder blocks. Both follow the order of `tokens.coordinates`. To restore a dense feature grid, allocate the full grid, scatter the features into the observed positions and preserve the mask.

```python
dense = features.new_zeros(tokens.token_mask.numel(), features.shape[-1])
dense[tokens.token_mask] = features
dense = dense.reshape(*tokens.grid, -1)
```

For time and position information, use `bt.side_info(window)`. Its time intervals follow the patch width and nominal sample rate. For grids, pass `coords` as a mapping from row name to a three-dimensional coordinate. Rows with missing coordinates have `coords_known=False`. For fMRI, supply `volume_stats` to include the run-level maps.

For supervised time-series classification, the [custom classification notebook](../examples/10_custom_classification.ipynb) combines decoder features and window statistics with `braintoken.classification.window_features`. It trains a new `ClassificationHead` for each task. The four pretrained checkpoints contain the tokenizers only.

## Saving tokens

To restore a sequence without the source waveform, save its input type, IDs, flat patch mask and checkpoint digest. The indices fit in signed 16-bit integers.

```python
restored = tokenizer.from_ids(
    tokens.entry,
    tokens.ids.cpu().numpy().astype(np.int16),
    tokens.token_mask.cpu().numpy(),
    checkpoint_sha256=tokens.checkpoint_sha256,
)
assert restored.ids.equal(tokens.ids)
```

Physical reconstruction additionally needs the sample mask, row order, units, timing, scales and offsets. For long recordings, move the start by the selected interval length in seconds. Save each row block with `row_offset` and `total_rows`. Reassemble the blocks for each interval and restore the physical values before concatenating intervals. The [archive notebook](../examples/07_token_archives.ipynb) and [standalone script](../examples/roundtrip.py) demonstrate this workflow.

## Memory and precision

- **Memory.** The model uses a fixed-size convolutional grid even for short inputs. Use `tiled=True` when reconstructing to process the last two convolutional stages in overlapping slabs. This changes only the reconstruction step. If only features are needed, call `decoder_features` directly.
- **Sequence length.** Attention memory grows with the number of observed patches. Reduce `n_time`, set `max_tokens` for a grid, or process fewer windows per batch. A token budget limits the length of one interval. It does not automatically iterate over the rest of the recording.
- **Hardware.** The bundled notebooks ran individually on an NVIDIA H100 with the PyTorch allocator capped at 12 GiB per process. This is an example-specific check. Full grids and other devices or software stacks can have different memory requirements.
- **Precision.** Inference uses FP32 with autocast and TF32 disabled inside the model calls. Hardware, backend and library differences can change individual nearest-code assignments. Tiled and full reconstruction can differ by floating-point rounding. Keep the software versions and checkpoint digest with your results.

## Verify an installation

The self-test uses synthetic signals and packaged reference IDs. The first command checks one checkpoint. The second checks all four and performs a round trip for each of the 16 input types.

```bash
python -m braintoken.selftest human
python -m braintoken.selftest all --all-inputs
```

The self-test verifies preprocessing and reports how many of the reference indices agree. The four reference cases cover human EEG, monkey spikes, mouse calcium imaging and running speed. Use `--exact` to require every reference ID to match. For other inputs the test checks token restoration, output geometry, finiteness and masked values.

To run the lightweight tests without weights or network access, install the development dependencies and run pytest from the repository root.

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```
