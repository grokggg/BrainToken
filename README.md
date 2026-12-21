<p align="center">
  <img src="assets/braintoken.png" width="344" alt="BrainToken">
</p>

<p align="center"><strong>Every brain signal. One vocabulary.</strong></p>

<p align="center">
  <a href="http://brainmu.com/braintoken"><picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/website-dark.svg">
    <img src="assets/website.svg" align="absmiddle" width="144" alt="Website"></picture></a>
</p>

<p align="center">
  🤗&nbsp;<a href="https://huggingface.co/collections/baai-brain/braintoken-1221-6b267adf9fb1ac3abf066658">Hugging&nbsp;Face</a>&nbsp;&nbsp;&nbsp;⚡&nbsp;<a href="#quickstart">Quickstart</a>&nbsp;
  &nbsp;📚&nbsp;<a href="#notebooks">Notebooks</a>&nbsp;&nbsp;&nbsp;📖&nbsp;<a href="docs/usage.md">Python&nbsp;API</a>
</p>

**BrainToken** converts neural and behavioral recordings into discrete tokens for **BrainMU 1.0**. A single architecture spans **eight modalities** across **humans**, **monkeys** and **mice**, from single-neuron spikes to whole-brain fMRI.

> **Systematic evaluation is underway.** Full results will accompany the **BrainMU 1.0 Technical Report**. We will continue to update GitHub and Hugging Face until the release of **BrainMU 1.0 Preview**.

## Architecture

<p align="center">
  <picture>
    <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="assets/architecture-mobile-dark.svg">
    <source media="(max-width: 640px)" srcset="assets/architecture-mobile.svg">
    <source media="(prefers-color-scheme: dark)" srcset="assets/architecture-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/architecture-light.svg">
    <img src="assets/architecture.svg" alt="Eight recording modalities pass through a 24-layer encoder, eight codebooks and a 24-layer decoder. Each token contains one index from each codebook.">
  </picture>
</p>

**One observed patch becomes one token.** In human EEG, a patch spans eight electrodes and eight time samples. In fMRI, it can cover an 8 × 8 × 8 block of voxels across two frames.

- **Encode.** Modality-specific convolutions turn patches into embeddings. A 24-layer Transformer uses spatial and temporal coordinates to place each patch in context.
- **Quantize.** The encoder output is projected into eight groups. Each group selects the nearest vector from its own codebook of 4,096 entries. Together, the eight indices form one token.
- **Reconstruct.** A 24-layer Transformer decodes the tokens at their original positions. A separate output head for each modality reconstructs the signal.

## Models

Choose the **human**, **monkey** or **mouse** model for neural recordings. The **behavior** model covers all three species. Each of the four models contributes eight codebooks to BrainToken’s vocabulary.

| Model | Recordings | Encoder | Total |
| --- | --- | ---: | ---: |
| [🤗 braintoken-1221-human](https://huggingface.co/baai-brain/braintoken-1221-human) | EEG, iEEG, MEG, fNIRS, fMRI | 357M | **785M** |
| [🤗 braintoken-1221-monkey](https://huggingface.co/baai-brain/braintoken-1221-monkey) | EEG, iEEG, fMRI, spikes, calcium events | 355M | **783M** |
| [🤗 braintoken-1221-mouse](https://huggingface.co/baai-brain/braintoken-1221-mouse) | EEG, spikes, calcium imaging | 323M | **717M** |
| [🤗 ~~Brainμ0~~](https://huggingface.co/baai-brain/brainmu-tokenizer)&ensp;*Mouse&nbsp;(legacy)*<br>Released&nbsp;Aug&nbsp;14,&nbsp;2026 | EEG, EMG, calcium imaging,<br>Neuropixels spikes | 323M | 739M |
| [🤗 braintoken-1221-behavior](https://huggingface.co/baai-brain/braintoken-1221-behavior) | Behavior and physiology across species | 310M | **650M** |

Encoder parameters include the input layers and the 24-layer Transformer (width 1,024, 16 heads). Totals also include the quantizer, decoder and output layers.

## Quickstart

Run the included EEG example on CPU or CUDA with Python 3.10+ and PyTorch 2.4+.

```bash
git clone https://github.com/BAAI-Brain-Inspired-Group/braintoken.git
cd braintoken
python -m pip install -e ".[examples]"
python examples/roundtrip.py human --output outputs/eeg.npz
```

The script downloads the human model on first use, encodes a 64-channel EEG trial into **1,328 tokens**, then reloads the archive and reconstructs the waveform.

[Python API](docs/usage.md) · [Prepare your own recordings](docs/inputs.md) · [Use local weights](docs/usage.md#offline-use)

## Notebooks

### From recordings to tokens and back

<p align="center">
  <picture>
    <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="assets/recordings-mobile-dark.svg">
    <source media="(max-width: 640px)" srcset="assets/recordings-mobile.svg">
    <source media="(prefers-color-scheme: dark)" srcset="assets/recordings-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/recordings-light.svg">
    <img src="assets/recordings.svg" alt="Human EEG, macaque spikes, mouse calcium fluorescence and running speed, each paired with its discrete codes and a reconstruction from those codes.">
  </picture>
</p>

Each recording and its reconstruction use the same scale. Each column in the token grid represents one token, with one index from each of the eight codebooks.

| Topic | Notebook |
| --- | --- |
| Human EEG | [Follow a patch through all eight codebooks](examples/01_human_eeg.ipynb) |
| Macaque motor cortex | [Encode spikes and local field potentials](examples/02_monkey_motor.ipynb) |
| Mouse calcium imaging | [Pair fluorescence traces with inferred events](examples/03_mouse_calcium.ipynb) |
| Behavior | [Reconstruct running speed and pupil area](examples/04_behavior.ipynb) |
| Human fMRI | [Restore BOLD volumes on the original grid](examples/05_human_fmri.ipynb) |
| MEG and fNIRS | [Group sensors and handle missing measurements](examples/06_meg_fnirs.ipynb) |
| **Your own labeled data** | [Extract features, train a classification head and evaluate it](examples/10_custom_classification.ipynb) |

We designed a **unified classification head** that reads frozen BrainToken features with a bidirectional GRU. Trained separately for each task, it was competitive with reference models on most classification tasks in our preliminary evaluation.

[Run the notebooks](examples/README.md) · [Save and restore tokens](examples/07_token_archives.ipynb) · [Example recordings](examples/data/README.md)

### What information do the tokens retain?

<p align="center">
  <picture>
    <source media="(max-width: 640px) and (prefers-color-scheme: dark)" srcset="assets/resting-eeg-mobile-dark.svg">
    <source media="(max-width: 640px)" srcset="assets/resting-eeg-mobile.svg">
    <source media="(prefers-color-scheme: dark)" srcset="assets/resting-eeg-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/resting-eeg-light.svg">
    <img src="assets/resting-eeg.svg" alt="Recorded and reconstructed spectra show a peak near 10 Hz with eyes closed. Each classifier score represents a four-second window from one of eight held-out participants.">
  </picture>
</p>

To test whether the tokens preserve differences between experimental conditions, we compare EEG from the same participants with their eyes open and closed.

- [**Alpha power**](examples/08_alpha_power.ipynb) · The stronger occipital peak near 10 Hz with eyes closed remains visible after reconstruction.
- [**Eye-state classification**](examples/09_eeg_decoding.ipynb) · A linear classifier uses frozen decoder features to distinguish the two conditions without reconstructing the waveform. We test it on eight held-out participants.

## License

The code and model weights use the [Apache 2.0 license](LICENSE). The [example recordings](examples/data/README.md) have separate licenses and attribution requirements.

## Citation

If you use BrainToken, its code or its pretrained weights in your research, please cite **BrainMU 1.0**.

```bibtex
@misc{brainmu2026,
  title = {{BrainMU 1.0}},
  author = {{BrainMU Team}},
  year = {2026},
  url = {https://brainmu.com}
}
```
