# BrainToken notebooks

Open any notebook on GitHub to see a complete run. To run it locally, start in the repository root.

```bash
python -m pip install -e ".[examples]"
python -m jupyter lab examples
```

The [example recordings](data/README.md) are included. Each notebook loads one checkpoint on demand. For a machine without network access, [prepare the weights locally](../docs/usage.md#offline-use). If GPU memory is limited, shut down one kernel before starting the next.

| Notebook | What you will do | Checkpoint |
| --- | --- | --- |
| [01 · Human EEG](01_human_eeg.ipynb) | Follow a patch through all eight codebooks and reconstruct the waveform. | `human` |
| [02 · Macaque motor cortex](02_monkey_motor.ipynb) | Encode spikes and local field potentials from the same electrode array. | `monkey` |
| [03 · Mouse calcium imaging](03_mouse_calcium.ipynb) | Pair fluorescence and inferred events for each cell. | `mouse` |
| [04 · Behavior](04_behavior.ipynb) | Preserve the timestamps of running speed and pupil area. | `behavior` |
| [05 · Human fMRI](05_human_fmri.ipynb) | Reconstruct BOLD frames and spatial maps on the source grid. | `human` |
| [06 · MEG and fNIRS](06_meg_fnirs.ipynb) | Group sensor components and mask missing measurements. | `human` |
| [07 · Token archives](07_token_archives.ipynb) | Save two windows and restore them in order, including gaps. | `human` |
| [08 · Alpha power](08_alpha_power.ipynb) | Compare eyes-open and eyes-closed spectra before and after reconstruction. | `human` |
| [09 · Eyes open or closed?](09_eeg_decoding.ipynb) | Classify eye state from frozen EEG features in unseen participants. | `human` |
| [10 · Your own labeled data](10_custom_classification.ipynb) | Extract frozen features, train the unified classification head and evaluate it on held-out groups. | Any one of the four |

Notebooks 08–10 run independently on the same [resting EEG recordings](data/README.md#human-eeg). We recommend a CUDA GPU for these examples. In Notebook 10, switch to your own task by supplying a file with signal windows, labels, group IDs and the sampling rate.

## Save and restore a recording

The first command saves a token archive for one EEG trial. The second reconstructs the waveform from that archive in a fresh process.

```bash
python examples/roundtrip.py human --output outputs/eeg.npz
python examples/roundtrip.py human --restore outputs/eeg.npz --signal outputs/eeg.npy
```

The reconstructed array has shape `[components, rows, time]` in physical units. Missing samples are `NaN`. For another recording, replace `human` with `monkey`, `mouse` or `behavior` in both commands and choose matching filenames.

The archive retains the IDs, checkpoint digest, masks, row order, units, normalization parameters and timestamps. Protect these files as you would the source recordings.

[Input guide](../docs/inputs.md) · [Python API](../docs/usage.md) · [Data credits](data/README.md)
