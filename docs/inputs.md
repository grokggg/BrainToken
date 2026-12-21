# Preparing your own recordings

[Overview](../README.md) · [Python API](usage.md) · [Examples](../examples/README.md)

Start with the checkpoint and input type. Each input has a fixed capacity and patch shape. A **row** represents one electrode, site or cell. A **component** represents one measurement at a row. For instance, HbO and HbR at one source–detector pair occupy two components of the same row.

## Input reference

For time series, dimensions are **rows × samples**. For fMRI, dimensions are **frames × x × y × z**. The leading component dimension is separate. Frequencies are in Hz.

| Input type | Sensor groups and default units | Supported rate | Window capacity | Patch |
| --- | --- | ---: | ---: | ---: |
| `human/eeg` | `eeg` in V | 128–1,024 | 256 × 3,840 | 8 × 8 |
| `human/ieeg` | `ieeg` in V or `ieeg_au` in arbitrary units | 128–1,024 | 256 × 3,840 | 8 × 8 |
| `human/meg` | `mag` or `grad_axial` in T, `grad_planar` in T/m | 300–1,200 | 384 × 2,400 | 8 × 8 |
| `human/fnirs` | `hbo` and `hbr` in mol/L | 4–10 | 128 × 320 | 8 × 8 |
| `human/fmri_dynamic` | Standardized BOLD frames | Native TR | 2 × 96³ | 2 × 8³ |
| `human/fmri_static` | Temporal mean and log variability | Run level | 1 × 96³ | 1 × 8³ |
| `monkey/eeg` | `eeg` in V | 128–1,024 | 256 × 3,840 | 8 × 8 |
| `monkey/ieeg` | `ieeg` in V | 128–1,024 | 256 × 3,840 | 8 × 8 |
| `monkey/spike` | `spike_count` per bin or `spike_rate` in Hz | 5–60 | 1,024 × 120 | 8 × 4 |
| `monkey/calcium` | `event` in arbitrary units | 1–30 | 512 × 60 | 8 × 1 |
| `monkey/fmri_dynamic` | Standardized BOLD frames | Native TR | 2 × 96³ | 2 × 8³ |
| `monkey/fmri_static` | Temporal mean and log variability | Run level | 1 × 96³ | 1 × 8³ |
| `mouse/eeg` | `eeg` in V | 128–1,024 | 1 × 5,120 | 1 × 8 |
| `mouse/spike` | `spike_count` per bin | 5–60 | 1,024 × 120 | 8 × 4 |
| `mouse/calcium` | `dff` as ΔF/F and `event` in arbitrary units | 1–30 | 512 × 60 | 8 × 1 |
| `behavior/continuous` | One named continuous variable | Native | 1 × 7,680 | 1 × 8 |

Inspect the input definition without loading a model.

```python
import braintoken as bt

entry = bt.get_entry("human/eeg")
print(entry.canvas, entry.patch)  # (256, 3840) (8, 8)
print(dict(entry.accepts_groups))  # {'eeg': 'V'}
print(entry.max_tokens)  # 15360
```

## Sampling and window length

Pass the acquisition rate as `fs`. The default rate for a grid is the lowest group rate, limited to the supported interval. If you request `rate_hz` explicitly, choose the default or one of the supported lower rates. The library applies a zero-phase low-pass filter when reducing a continuous signal’s rate. The filtering requires 22 source samples or more. Missing values affected by the filter remain masked.

Use `n_time` for the requested number of **output** samples. By default, the grid spans its full time capacity, padded wherever the source has ended. For fNIRS the default covers 30 seconds, rounded up to the next complete patch. Use `window_start_s` for the start relative to the recording. Input padding does not create observations.

```python
import numpy as np
import braintoken as bt

entry = bt.get_entry("human/eeg")
group = bt.GroupSignal("eeg", np.zeros((64, 1000), dtype=np.float32), fs=250.0)
rates = bt.rate_resolution(entry, [group])
print(rates["candidates_hz"])  # [128.0, 250.0]
length = bt.window_length(entry, n_rows=64, rate_hz=250, max_tokens=1024)
print(f"{length} samples per channel")  # 1024 samples per channel
```

Downsampling removes high-frequency content. To preserve frequencies above 30 Hz, plan for at least 256 Hz for scalp or intracranial EEG and 800 Hz for MEG where possible. Higher rates also increase the token count per second. If resampling a low-rate recording externally, use a band-limited method. Upsampling cannot restore unrecorded frequencies.

## EEG and iEEG

Supply an array of shape `[channels, samples]`. Convert microvolts to volts by multiplying by `1e-6`. Use `channel_names` to preserve acquisition order and to identify rows during reconstruction. Channel names do not reorder the signal. Human iEEG in arbitrary units uses `group="ieeg_au"`. Use the same units and row order across windows.

[Human EEG tutorial](../examples/01_human_eeg.ipynb) · [Macaque voltage example](../examples/02_monkey_motor.ipynb)

## MEG

A row describes one sensor position. For Elekta or MEGIN triplets, provide the full channel names. For example, `MEG0111`, `MEG0112` and `MEG0113` map to one row in the component order below. Other systems can specify matching `positions` and explicit `slots` on each `GroupSignal`.

| Component index | Group | Measurement |
| ---: | --- | --- |
| 0 | `mag` or `grad_axial` | Magnetometer or axial recording in T |
| 1 | `grad_planar` | First planar gradiometer in T/m |
| 2 | `grad_planar` | Second planar gradiometer in T/m |

The tokenizer expects preprocessed sensor data. Apply system-specific calibration and interference suppression before preparing the window. Verify the physical units in the source file.

## fNIRS

Convert light intensities to changes in hemoglobin concentration first. Give the two groups `hbo` and `hbr` the same source–detector position labels. Their component indices are 0 and 1, respectively. The default unit `M` denotes mol/L. If the source uses µmol/L, multiply the values by `1e-6`.

```python
import numpy as np
import braintoken as bt

with np.load("examples/data/human_fnirs.npz") as data:
    pairs = data["positions"].tolist()
    groups = [
        bt.GroupSignal(name, data[name], float(data["fs"]), positions=pairs)
        for name in ("hbo", "hbr")
    ]

[window] = bt.prepare_grid(bt.get_entry("human/fnirs"), groups, n_time=300)
print(len(window.rows))  # 50
```

[MEG and fNIRS tutorial](../examples/06_meg_fnirs.ipynb)

## Spikes and calcium imaging

- **Spikes.** Bin events before tokenization. Set `fs` to the reciprocal of `bin_size_s`. Counts and rates must be nonnegative. For monkey firing rates, the tokenizer converts Hz to counts before resampling. The inverse transform reports rates in Hz.
- **Rebinning.** Binned counts and inferred events are redistributed by the overlap of source and target bins. Upsampling a count stream is unsupported. A target bin that touches missing counts or extends beyond the source is masked.
- **Calcium.** For mouse fluorescence and events, give each cell the same position label in both groups. A mouse recording can also contain just one of the two components. The monkey model accepts inferred events only. For a static response matrix, `static_response=i` selects a single stimulus column and normalizes it with a common group RMS scale.

[Spike tutorial](../examples/02_monkey_motor.ipynb) · [Calcium tutorial](../examples/03_mouse_calcium.ipynb)

## fMRI

Start with registered images in RAS orientation. The target grids are **97 × 115 × 97 at 2 mm** for human MNI data and **102 × 102 × 102 at 1 mm** for monkey MEBRAIN data. Check the template, orientation, voxel spacing, affine and alignment of the brain mask before tokenization. Registration and spatial resampling are external steps.

1. Pass a `[time, x, y, z]` run and a Boolean brain mask to `bt.volume_statistics`. The result includes per-voxel means, standard deviations and a scale floor.
2. For dynamic fMRI, supply one or two consecutive frames, the run statistics and the native repetition time `tr_s`. The encoder uses voxelwise standardized BOLD values.
3. For static fMRI, supply the same statistics and `tr_s` without frames. The two components represent the standardized mean and a clipped log ratio of temporal variability.
4. Keep the original affine, frame indices and `window.extra["volume_placement"]`. The crop or padding places the volume on a 96³ grid. A brain mask that cannot fit this grid raises an error.

The decoder returns standardized values for volumes. Use the observation mask when displaying a reconstruction. Compute normalization statistics only from frames available at the time of encoding.

[Human fMRI tutorial](../examples/05_human_fmri.ipynb)

## Behavior

Supply a single 1D variable per window. Pass `fs` in Hz for regular sampling or strictly increasing `timestamps` in seconds. The median timestamp interval sets the nominal rate. Behavior samples stay on the acquisition clock. Keep the original timestamps if sampling is irregular.

Use `bt.behavior_variables()` to list accepted names. The variable selects its normalization rule. For example, use `variable="running_speed", unit="cm/s"` for running speed and `variable="psg_spo2", unit="%"` for oxygen saturation expressed on a 0–100 scale. Use `start_sample` to select a later interval.

[Behavior tutorial](../examples/04_behavior.ipynb)
