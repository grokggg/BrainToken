"""Rebuild the small tutorial arrays from the source recordings.

The examples already include these arrays. Run this script only to reproduce
the conversion. Source versions, credits and licenses are in data/README.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import edfio
import h5py
import mne
import nibabel as nib
import numpy as np
from scipy.ndimage import affine_transform, map_coordinates
from scipy.signal import resample_poly

import braintoken as bt

DATA = Path(__file__).resolve().parent / "data"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_files(directory: Path, download: bool) -> None:
    directory.mkdir(exist_ok=True, parents=True)
    sources = json.loads((DATA / "sources.json").read_text(encoding="utf-8"))
    for name, source in sources.items():
        path = directory / name
        if not path.exists() and download:
            print(f"Downloading {name}")
            with NamedTemporaryFile(dir=directory, delete=False) as temp:
                partial = Path(temp.name)
            try:
                with urlopen(source["url"], timeout=120) as response, partial.open("wb") as output:
                    shutil.copyfileobj(response, output)
                if sha256(partial) != source["sha256"]:
                    raise ValueError(f"Incomplete or unexpected download for {name}")
                partial.replace(path)
            finally:
                partial.unlink(missing_ok=True)
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing. Use --download to fetch source files.")
        if sha256(path) != source["sha256"]:
            raise ValueError(f"Checksum mismatch for {path}")


def read_eeg(path: Path) -> tuple[np.ndarray, list[str]]:
    recording = edfio.read_edf(path)
    if any(s.sampling_frequency != 160 or s.physical_dimension != "uV" for s in recording.signals):
        raise ValueError(f"Unexpected sampling rate or unit in {path}")
    channels = [label.rstrip(".").upper() for label in recording.labels]
    volts = np.stack([s.data for s in recording.signals]) * 1e-6
    return volts.astype(np.float32), channels


def human(source: Path, output: Path) -> None:
    # Run 3 starts with rest, right fist, rest and left fist. Each pair lasts 8.3 s.
    eeg, channels = read_eeg(source / "S001R03.edf")
    np.savez_compressed(
        output / "human_eeg.npz",
        eeg=eeg[:, :1328],
        second_trial=eeg[:, 1328:2656],
        channels=channels,
        fs=160.0,
        cue_s=4.2,
    )
    posterior = "P7 P5 P3 P1 PZ P2 P4 P6 P8 PO7 PO3 POZ PO4 PO8 O1 O2".split()
    windows, subjects, labels, starts = [], [], [], []
    for subject in range(1, 41):
        for run in (1, 2):
            eeg, names = read_eeg(source / f"S{subject:03d}R{run:02d}.edf")
            rows = [names.index(name) for name in posterior]
            for start in (8, 20, 32, 44):
                windows.append(eeg[rows, start * 160 : (start + 4) * 160])
                subjects.append(subject)
                labels.append(run - 1)
                starts.append(start)
    np.savez_compressed(
        output / "resting_eeg.npz",
        eeg=np.stack(windows),
        subjects=subjects,
        labels=labels,
        channels=posterior,
        fs=160.0,
        start_s=starts,
    )


def local_field_potentials(path: Path, start: int, seconds: int) -> np.ndarray:
    """Read the neural channels from the first continuous Blackrock NSx packet."""
    with path.open("rb") as stream:
        header = stream.read(314)
        header_size = struct.unpack_from("<I", header, 10)[0]
        period, clock = struct.unpack_from("<II", header, 286)
        channel_count = struct.unpack_from("<I", header, 310)[0]
        if header[:10] != b"NEURALCD\x02\x03" or clock / period != 1000:
            raise ValueError("Expected NSx 2.3 at 1 kHz")
        gains = []
        for index in range(96):
            channel = stream.read(66)
            number = struct.unpack_from("<H", channel, 2)[0]
            lo, hi, vmin, vmax, unit = struct.unpack_from("<hhhh16s", channel, 22)
            if number != index + 1 or unit.rstrip(b"\0") != b"uV" or lo != -hi or vmin != -vmax:
                raise ValueError("Unexpected electrode calibration")
            gains.append((vmax - vmin) / (hi - lo) * 1e-6)
        stream.seek(header_size)
        kind, timestamp, samples = struct.unpack("<BII", stream.read(9))
        if kind != 1 or timestamp != 0 or samples < (start + seconds) * 1000:
            raise ValueError("Requested interval falls outside the first data packet")
        stream.seek(start * 1000 * channel_count * 2, 1)
        raw = np.fromfile(stream, dtype="<i2", count=seconds * 1000 * channel_count)
    return (raw.reshape(-1, channel_count)[:, :96] * gains).T.astype(np.float32)


def monkey(source: Path, output: Path) -> None:
    """Pair binned, sorted spikes with a field potential from each electrode."""
    start, seconds = 30, 2
    path = source / "i140703-001-03.nev"
    with path.open("rb") as stream:
        header = stream.read(28)
    offset, packet_bytes, clock, _ = struct.unpack_from("<IIII", header, 12)
    if header[:10] != b"NEURALEV\x02\x03" or clock != 30000:
        raise ValueError("Expected NEV 2.3 with a 30 kHz clock")
    dtype = np.dtype(
        [("tick", "<u4"), ("channel", "<u2"), ("unit", "u1"), ("payload", f"V{packet_bytes - 7}")]
    )
    events = np.memmap(path, dtype=dtype, offset=offset, mode="r")
    keep = (
        (events["channel"] >= 1)
        & (events["channel"] <= 96)
        & (events["unit"] >= 1)
        & (events["unit"] < 255)
        & (events["tick"] >= start * clock)
        & (events["tick"] < (start + seconds) * clock)
    )
    selected = events[keep]
    bins_per_second = 50
    bins = (selected["tick"] - start * clock) // (clock // bins_per_second)
    counts = np.zeros((96, seconds * bins_per_second), dtype=np.int16)
    np.add.at(counts, (selected["channel"] - 1, bins), 1)
    volts = local_field_potentials(source / "i140703-001.ns2", start, seconds)
    np.savez_compressed(
        output / "monkey_motor.npz",
        counts=counts,
        lfp=volts,
        start_s=start,
        electrodes=np.arange(1, 97),
        bin_s=1 / bins_per_second,
        fs=1000.0,
    )


def mouse(source: Path, output: Path) -> None:
    """Pair fluorescence and inferred events. Retain native behavior timestamps."""
    with h5py.File(source / "imaging.nwb", "r") as nwb:
        session = nwb["processing/brain_observatory_pipeline"]
        fluorescence = session["Fluorescence/DfOverF"]
        events = session["l0_events/true_false_events"]
        if not np.array_equal(fluorescence["rois"][:], events["rois"][:]):
            raise ValueError("The two imaging measurements use different cell orders")
        region = slice(1800, 1980)
        times = fluorescence["timestamps"][region]
        if not np.array_equal(times, events["timestamps"][region]):
            raise ValueError("Imaging samples are misaligned")
        # Group three native frames per bin to respect the input's time capacity.
        dff = fluorescence["data"][region].reshape(60, 3, -1).mean(axis=1)
        event = events["data"][region].reshape(60, 3, -1).sum(axis=1)
        np.savez_compressed(
            output / "mouse_imaging.npz",
            dff=dff.T.astype(np.float32),
            events=event.T.astype(np.float32),
            cells=fluorescence["rois"][:],
            fs=1 / (3 * np.median(np.diff(times))),
            timestamps=times[::3],
        )
        speed = session["RunningBehavior/running_speed"]
        pupil = session["EyeBehavior/pupil_area"]
        region = slice(1800, 2700)
        np.savez_compressed(
            output / "mouse_behavior.npz",
            speed=speed["data"][region].astype(np.float32),
            pupil_area=pupil["data"][region].astype(np.float32),
            speed_times=speed["timestamps"][region],
            pupil_times=pupil["timestamps"][region],
        )


def meg(source: Path, output: Path) -> None:
    """Use the provided fine calibration and cross-talk measurements for SSS."""
    raw = mne.io.read_raw_fif(
        source / "sub-155_task-rest_meg.fif", allow_maxshield=True, verbose="ERROR"
    )
    raw.crop(tmin=30.0, tmax=32.0, include_tmax=False).load_data(verbose="ERROR")
    cleaned = mne.preprocessing.maxwell_filter(
        raw,
        calibration=source / "sub-155_acq-calibration_meg.dat",
        cross_talk=source / "sub-155_acq-crosstalk_meg.fif",
        verbose="WARNING",
    )
    result = {}
    for kind in ("mag", "grad"):
        indices = mne.pick_types(cleaned.info, meg=kind)
        result[kind] = cleaned.get_data(picks=indices).astype(np.float32)
        result[kind + "_names"] = [cleaned.ch_names[i] for i in indices]
    np.savez_compressed(output / "human_meg.npz", fs=cleaned.info["sfreq"], **result)


def fnirs(source: Path, output: Path) -> None:
    """Convert two optical wavelengths into paired HbO and HbR concentration changes."""
    with h5py.File(source / "sub-31_task-auditory_run-01_nirs.snirf", "r") as f:
        nirs = f["nirs"]
        data = nirs["data"]
        probe = nirs["probe"]
        if nirs["metaDataTags/LengthUnit"][()] != b"cm":
            raise ValueError("Expected probe coordinates in centimeters")
        # This SNIRF file nests measurementList1, ... under measurementList.
        # Match by source, detector and wavelength instead of relying on column order.
        measurements = data["measurementList"]
        columns = {}
        for i in range(len(measurements)):
            record = measurements[f"measurementList{i + 1}"]
            src = int(record["sourceIndex"][()])
            detector = int(record["detectorIndex"][()])
            index = int(record["wavelengthIndex"][()]) - 1
            wavelength = int(probe["wavelengths"][index])
            columns[(src, detector, wavelength)] = i

        pairs = sorted({(s, d) for s, d, _ in columns})
        ordered = [(s, d, nm) for s, d in pairs for nm in (730, 850)]
        names = [f"S{s}_D{d} {nm}" for s, d, nm in ordered]
        positions = [f"S{s}_D{d}" for s, d in pairs]
        intensity = data["dataTimeSeries"][:].T[[columns[key] for key in ordered]]
        if not np.all(np.isfinite(intensity) & (intensity > 0)):
            raise ValueError("Expected finite positive light intensities")
        fs = round(1 / np.median(np.diff(data["time"][:])), 6)
        if fs != 11:
            raise ValueError("Expected a sampling frequency of 11 Hz")
        info = mne.create_info(names, fs, "fnirs_cw_amplitude")
        for channel, (s, d, nm) in zip(info["chs"], ordered, strict=True):
            a = np.r_[probe["sourcePos2D"][s - 1], 0.0] / 100
            b = np.r_[probe["detectorPos2D"][d - 1], 0.0] / 100
            channel["loc"][:10] = np.r_[(a + b) / 2, a, b, nm]
    raw = mne.io.RawArray(intensity, info, verbose="ERROR")
    optical = mne.preprocessing.nirs.optical_density(raw)
    hb = mne.preprocessing.nirs.beer_lambert_law(optical, ppf=6.0)
    # Low-pass before converting 11 Hz to 10 Hz, then retain a 30-second window.
    values = resample_poly(hb.get_data(), up=10, down=11, axis=1)[:, 300:600]
    for name, title in zip(hb.ch_names[::2], positions, strict=True):
        if name != title + " hbo":
            raise ValueError("Unexpected source and detector order after conversion")
    np.savez_compressed(
        output / "human_fnirs.npz",
        hbo=values[0::2].astype(np.float32),
        hbr=values[1::2].astype(np.float32),
        fs=10.0,
        positions=positions,
    )


def fmri(source: Path, output: Path) -> None:
    """Resample an MNI-space run onto a 2 mm RAS grid and keep two frames."""
    bold = nib.load(source / "preproc_bold.nii.gz")
    brain = nib.load(source / "brain_mask.nii.gz")
    if bold.shape[:3] != brain.shape or not np.allclose(bold.affine, brain.affine):
        raise ValueError("Run and mask must share a grid")
    if nib.aff2axcodes(bold.affine) != ("R", "A", "S"):
        raise ValueError("Expected an RAS image")

    # The source is registered to MNI152NLin6Asym. This operation changes the
    # sampling lattice only. It does not perform nonlinear template registration.
    shape = (97, 115, 97)
    affine = np.diag([2.0, 2.0, 2.0, 1.0])
    affine[:3, 3] = [-96.5, -132.5, -78.5]
    transform = np.linalg.solve(bold.affine, affine)
    mask = affine_transform(np.asarray(brain.dataobj), transform, output_shape=shape, order=0) > 0
    coords = nib.affines.apply_affine(transform, np.argwhere(mask)).T

    # Keep only in-mask time courses while computing run statistics. Independent
    # voxels can be packed into a narrow 3D array for volume_statistics.
    data = bold.get_fdata(dtype=np.float32, caching="unchanged")
    series = np.empty((bold.shape[-1], coords.shape[1]), dtype=np.float32)
    for index in range(len(series)):
        map_coordinates(data[..., index], coords, order=1, output=series[index])
    del data
    stats = bt.volume_statistics(series[:, :, None, None], np.ones((series.shape[1], 1, 1), bool))

    def unpack(values):
        array = np.zeros(shape, dtype=values.dtype)
        array[mask] = values.reshape(-1)
        return array

    valid = unpack(stats.brain_mask)
    frames = np.stack([unpack(series[i]) for i in (100, 101)])
    frames[:, ~valid] = 0
    np.savez_compressed(
        output / "human_fmri.npz",
        frames=frames,
        frame_indices=[100, 101],
        mean_volume=unpack(stats.mean_volume).astype(np.float32),
        std_volume=unpack(stats.std_volume).astype(np.float32),
        brain_mask=valid,
        std_floor=stats.std_floor,
        global_mean=stats.global_mean,
        global_std=stats.global_std,
        tr_s=round(float(bold.header.get_zooms()[3]), 6),
        affine=affine,
        n_frames=len(series),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Directory for original files")
    parser.add_argument(
        "--output", type=Path, required=True, help="Directory for rebuilt NPZ files"
    )
    parser.add_argument(
        "--download", action="store_true", help="Download missing source recordings"
    )
    args = parser.parse_args()
    source_files(args.source, args.download)
    args.output.mkdir(exist_ok=True, parents=True)
    for convert in (human, monkey, mouse, meg, fnirs, fmri):
        convert(args.source, args.output)


if __name__ == "__main__":
    main()
