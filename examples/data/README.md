# Example recordings

These excerpts let you run the notebooks without finding, downloading and converting complete studies. The [source manifest](sources.json) lists the original files, URLs and SHA-256 digests. The [conversion script](../prepare_data.py) documents every transformation. The sample licenses are independent of the Apache 2.0 software license.

## Human EEG

G. Schalk (2009), [EEG Motor Movement/Imagery Dataset, version 1.0.0](https://doi.org/10.13026/C28G6P), PhysioNet. The data are available under the [Open Data Commons Attribution License 1.0](https://opendatacommons.org/licenses/by/1-0/). Please also cite the [BCI2000 publication](https://pubmed.ncbi.nlm.nih.gov/15188875/) and the [PhysioNet resource paper](https://pubmed.ncbi.nlm.nih.gov/10851218/).

- `human_eeg.npz` contains the first two rest and movement intervals of [S001R03.edf](https://physionet.org/files/eegmmidb/1.0.0/S001/S001R03.edf). Each has 64 channels and 1,328 samples at 160 Hz. The first cue appears at 4.2 seconds.
- `resting_eeg.npz` contains four nonoverlapping four-second intervals starting at 8, 20, 32 and 44 seconds in each of runs 1 and 2 for S001 through S040. We retain 16 posterior electrodes in a fixed order. Run 1 is eyes open (0), run 2 is eyes closed (1).
- We converted microvolts to volts, removed trailing periods from labels and uppercased the channel names. The EEG plots and token illustrations use these adapted data.

The [alpha power](../08_alpha_power.ipynb), [eye-state classification](../09_eeg_decoding.ipynb) and [custom classification](../10_custom_classification.ipynb) notebooks use the same 320 resting EEG windows. The derived plots follow the same data terms.

## Macaque motor cortex

T. Brochier and colleagues, [Massively parallel multi-electrode recordings of macaque motor cortex during an instructed delayed reach-to-grasp task](https://doi.org/10.12751/g-node.f83565). Credit the Institut de Neurosciences de la Timone (INT), UMR 7289, CNRS – Aix Marseille Université, Marseille, France, and the Institute of Neuroscience and Medicine (INM-6), Forschungszentrum Jülich, Jülich, Germany.

`monkey_motor.npz` contains seconds 30–32 of session `i140703-001`. We kept sorted events with unit labels 1–254, pooled them by electrode and counted spikes in 20 ms bins. We converted the matching 1 kHz local field potentials to volts using the channel calibrations in the NSx header. Each array retains the original order of electrodes 1–96.

The [data directory](https://gin.g-node.org/doi/multielectrode_grasp/src/master/datasets) credits the providers under CC BY 4.0. Its [LICENSE.txt](https://gin.g-node.org/doi/multielectrode_grasp/src/master/datasets/LICENSE.txt) specifies Attribution-ShareAlike. We distribute this adapted excerpt and the derived macaque plots under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

## Mouse calcium imaging and behavior

Allen Institute, G. K. Ocker, S. de Vries, M. Buice, D. Millman, S. Caldejon, I. Kato, E. K. Lee, J. Luviano, C. Nayan, T. V. Nguyen, K. North, S. Seid, C. White and J. Lecoq (2026), [Run Tuning in the Mouse Visual Cortex, version 0.260925.2301](https://doi.org/10.48324/dandi.000050/0.260925.2301). DANDI Archive. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Both files come from session `sub-675861517_ses-698363196`. The derived arrays and plots use the same attribution.

- `mouse_imaging.npz` contains 90 regions of interest. From the zero-based frame interval `[1800, 1980)` we averaged ΔF/F and summed inferred event magnitudes in groups of three frames. The timestamps mark the start of each group. The nominal rate follows the median frame spacing.
- `mouse_behavior.npz` retains running speed, pupil area and the original timestamps at sample indices `[1800, 2700)` in each series. Speed is in cm/s. Pupil area retains the source scale.

## Human fMRI

[XCP_WALKTHROUGH, version 1.0.1](https://doi.org/10.18112/openneuro.ds004450.v1.0.1), OpenNeuro. [CC0](https://creativecommons.org/publicdomain/zero/1.0/).

`human_fmri.npz` uses a resting-state fMRIPrep derivative from `sub-20712`, session `12367`, run 1. The BOLD data are registered to MNI152NLin6Asym. We sampled that image on a 97 × 115 × 97 RAS grid with 2 mm spacing and origin (−96.5, −132.5, −78.5) mm. We used trilinear interpolation for BOLD and nearest-neighbor interpolation for the brain mask. This step changes the sampling lattice and does not apply another anatomical registration.

The archive contains masked frames 100 and 101 (zero-based), the affine, repetition time and run statistics from all 522 frames. It includes temporal means, standard deviations, a scale floor, a brain mask and global statistics. The [volume tutorial](../05_human_fmri.ipynb) describes how to map reconstructions back to this grid.

## Human MEG

S. K. Herbst and colleagues, [Alpha power indexes working memory load for durations, version 1.0.0](https://doi.org/10.18112/openneuro.ds006720.v1.0.0), OpenNeuro. [Corresponding preprint](https://doi.org/10.1101/2025.05.12.653390). [CC0](https://creativecommons.org/publicdomain/zero/1.0/).

`human_meg.npz` contains seconds 30–32 of the resting recording for `sub-155`. We applied signal space separation with MNE-Python and the supplied fine calibration and cross-talk files. The excerpt contains 102 magnetometers and 204 planar gradiometers sampled at 1 kHz. Channel names identify the three components at each site.

## Human fNIRS

K. Shi, X. Yuan, X. Liu, R. Dai, N. Li, Y. Fu, N. Jiang and J. He, [CuBiAAD, version 1.0.0](https://doi.org/10.18112/openneuro.ds008892.v1.0.0), OpenNeuro. [CC0](https://creativecommons.org/publicdomain/zero/1.0/).

`human_fnirs.npz` contains seconds 30–60 of auditory run 1 for `sub-31`. We paired the 730 and 850 nm intensities by source and detector. We converted the 2D probe coordinates from centimeters to meters, computed optical density and used the modified Beer–Lambert law with a partial pathlength factor of 6. A polyphase filter resampled 11 Hz to 10 Hz. The two concentration arrays contain changes in HbO and HbR in mol/L for 50 pairs.

## Rebuild the excerpts

This optional step downloads about 1.9 GB. Run it from the repository root with several gigabytes of free memory. It writes to a separate directory so you can compare the results with the bundled arrays.

```bash
python -m pip install -e ".[data]"
python examples/prepare_data.py --download --source outputs/sources --output outputs/rebuilt
```

If all 90 original files are already in `outputs/sources`, omit `--download`. The script checks each source digest before conversion. An upstream file that has changed will fail the check. Small floating-point differences in derived data can arise from library versions and numerical backends.
