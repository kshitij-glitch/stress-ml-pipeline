"""Data loading utilities for wearable stress datasets.

Supports loading and 1 Hz label alignment for:
- WESAD (Empatica E4 wrist signals: BVP, EDA, TEMP, ACC)
- Stress-Predict (`intial-predictreview2`, Empatica E4 CSVs + combined 1 Hz binary labels)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

WESAD_WRIST_RATES: Dict[str, int] = {
    "BVP": 64,
    "EDA": 4,
    "TEMP": 4,
    "ACC": 32,
}
WESAD_LABEL_RATE: int = 700
E4_ACC_LSB_PER_G: float = 64.0  # Empatica E4 ACC raw units are 1/64 g

# WESAD protocol label IDs
LABEL_TRANSIENT = 0
LABEL_BASELINE = 1
LABEL_STRESS = 2
LABEL_AMUSEMENT = 3
LABEL_MEDITATION = 4


@dataclass(frozen=True)
class SubjectData:
    """Standardized container for a single subject's wrist signals and labels."""

    subject_id: str
    dataset: str
    signals: Dict[str, np.ndarray]
    sampling_rates: Dict[str, int]
    labels_1hz: np.ndarray
    binary_labels_1hz: np.ndarray

    @property
    def duration_seconds(self) -> int:
        """Total recording duration in whole seconds."""
        return int(len(self.labels_1hz))


def downsample_labels_to_1hz(
    labels: np.ndarray,
    label_rate: int = WESAD_LABEL_RATE,
) -> np.ndarray:
    """Downsample high-frequency protocol labels to 1 Hz via majority vote per second.

    Args:
        labels: 1D array of integer protocol labels sampled at ``label_rate`` Hz.
        label_rate: Original sampling rate of ``labels`` in Hz (default 700 for WESAD).

    Returns:
        1D integer array of length ``len(labels) // label_rate`` at 1 Hz.
    """
    arr = np.asarray(labels, dtype=np.int64).ravel()
    if label_rate <= 0:
        raise ValueError(f"label_rate must be positive, got {label_rate}")
    n_seconds = len(arr) // label_rate
    if n_seconds == 0:
        raise ValueError(
            f"Label array of length {len(arr)} is shorter than 1 second at {label_rate} Hz."
        )

    blocks = arr[: n_seconds * label_rate].reshape(n_seconds, label_rate)
    # Fast path: if all samples in a second are identical, no bincount needed
    uniform_mask = np.all(blocks == blocks[:, :1], axis=1)
    out = blocks[:, 0].copy()
    for idx in np.where(~uniform_mask)[0]:
        vals, counts = np.unique(blocks[idx], return_counts=True)
        out[idx] = vals[np.argmax(counts)]
    return out


def map_wesad_labels_to_binary(
    labels_1hz: np.ndarray,
    include_amusement_meditation: bool = False,
) -> np.ndarray:
    """Map WESAD protocol labels to binary stress labels.

    Mapping:
        - ``1`` (Baseline) -> ``0`` (non-stress)
        - ``2`` (Stress / TSST) -> ``1`` (stress)
        - ``3`` (Amusement) & ``4`` (Meditation) -> ``0`` if
          ``include_amusement_meditation`` is True, else ``-1`` (ignore)
        - All other labels (``0`` transient, ``5``, ``6``, ``7``) -> ``-1`` (ignore)
    """
    arr = np.asarray(labels_1hz, dtype=np.int64)
    binary = np.full(arr.shape, -1, dtype=np.int64)
    binary[arr == LABEL_BASELINE] = 0
    binary[arr == LABEL_STRESS] = 1
    if include_amusement_meditation:
        binary[(arr == LABEL_AMUSEMENT) | (arr == LABEL_MEDITATION)] = 0
    return binary


def load_wesad_subject(
    subject_dir: Path | str,
    include_amusement_meditation: bool = False,
) -> SubjectData:
    """Load Empatica E4 wrist signals and 1 Hz labels for one WESAD subject."""
    s_dir = Path(subject_dir)
    subject_id = s_dir.name
    pkl_path = s_dir / f"{subject_id}.pkl"
    if not pkl_path.exists():
        raise FileNotFoundError(f"WESAD pickle not found: {pkl_path}")

    with pkl_path.open("rb") as f:
        raw = pickle.load(f, encoding="latin1")

    wrist = raw["signal"]["wrist"]
    labels_1hz = downsample_labels_to_1hz(raw["label"], WESAD_LABEL_RATE)
    n_sec = len(labels_1hz)

    signals: Dict[str, np.ndarray] = {}
    for ch, rate in WESAD_WRIST_RATES.items():
        if ch not in wrist:
            raise KeyError(f"Missing wrist channel '{ch}' in {pkl_path}")
        arr = np.asarray(wrist[ch], dtype=np.float64)
        expected_len = n_sec * rate
        if len(arr) < expected_len:
            raise ValueError(
                f"{subject_id} channel {ch} shorter than labels ({len(arr)} < {expected_len})"
            )
        arr = arr[:expected_len]
        if ch == "ACC":
            if arr.ndim != 2 or arr.shape[1] != 3:
                raise ValueError(f"{subject_id} ACC expected shape (N, 3), got {arr.shape}")
            arr = arr / E4_ACC_LSB_PER_G
        else:
            arr = arr.ravel()
        signals[ch] = arr

    binary_labels_1hz = map_wesad_labels_to_binary(
        labels_1hz,
        include_amusement_meditation=include_amusement_meditation,
    )

    return SubjectData(
        subject_id=subject_id,
        dataset="WESAD",
        signals=signals,
        sampling_rates=dict(WESAD_WRIST_RATES),
        labels_1hz=labels_1hz,
        binary_labels_1hz=binary_labels_1hz,
    )


def list_wesad_subjects(wesad_root: Path | str) -> List[str]:
    """Return sorted WESAD subject IDs (e.g., ['S2', 'S3', ..., 'S17'])."""
    root = Path(wesad_root)
    if not root.exists():
        raise FileNotFoundError(f"WESAD root directory not found: {root}")
    subjects = [
        p.name
        for p in root.iterdir()
        if p.is_dir() and p.name.startswith("S") and p.name[1:].isdigit()
    ]
    return sorted(subjects, key=lambda s: int(s[1:]))


def load_wesad_dataset(
    wesad_root: Path | str,
    subjects: Optional[Sequence[str]] = None,
    include_amusement_meditation: bool = False,
) -> List[SubjectData]:
    """Load multiple WESAD subjects into a list of SubjectData objects."""
    root = Path(wesad_root)
    target_subjects = list(subjects) if subjects is not None else list_wesad_subjects(root)
    return [
        load_wesad_subject(root / sid, include_amusement_meditation=include_amusement_meditation)
        for sid in target_subjects
    ]


def _read_e4_csv(csv_path: Path, is_acc: bool = False) -> Tuple[int, int, np.ndarray]:
    """Parse an Empatica E4 CSV (row 0 = unix start time, row 1 = sample rate Hz)."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Empatica E4 CSV not found: {csv_path}")
    with csv_path.open("r", encoding="utf-8") as f:
        header_t0 = f.readline().strip().split(",")[0]
        header_fs = f.readline().strip().split(",")[0]
        t0 = int(round(float(header_t0)))
        fs = int(round(float(header_fs)))
        arr = np.loadtxt(f, delimiter=",", dtype=np.float64)

    if is_acc:
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.shape[1] != 3:
            raise ValueError(f"{csv_path} expected 3 ACC columns, got {arr.shape}")
    else:
        arr = arr.ravel()
    return t0, fs, arr


def list_stress_predict_subjects(dataset_root: Path | str) -> List[str]:
    """Return sorted Stress-Predict subject folder IDs present in combined labels CSV."""
    root = Path(dataset_root)
    comb_path = root / "Processed_data" / "Improved_All_Combined_hr_rsp_binary.csv"
    raw_dir = root / "Raw_data"
    if not comb_path.exists():
        raise FileNotFoundError(f"Combined Stress-Predict labels not found: {comb_path}")

    participants = pd.read_csv(comb_path, usecols=["Participant"])["Participant"].unique()
    available = []
    for p in sorted(int(x) for x in participants):
        sid = f"S{p:02d}"
        if (raw_dir / sid).is_dir():
            available.append(sid)
    return available


def load_stress_predict_subject(
    subject_dir: Path | str,
    combined_df: pd.DataFrame,
) -> SubjectData:
    """Load Empatica E4 wrist CSVs and 1 Hz binary labels for one Stress-Predict subject."""
    s_dir = Path(subject_dir)
    folder_id = s_dir.name
    if not folder_id.startswith("S") or not folder_id[1:].isdigit():
        raise ValueError(f"Unexpected Stress-Predict subject folder name: {folder_id}")
    participant_num = int(folder_id[1:])

    sub_comb = combined_df[combined_df["Participant"] == participant_num].sort_values("Time(sec)")
    if sub_comb.empty:
        raise ValueError(f"No labels found in combined CSV for Participant {participant_num}")

    raw_channels: Dict[str, Tuple[int, int, np.ndarray]] = {}
    for ch in WESAD_WRIST_RATES:
        t0, fs, arr = _read_e4_csv(s_dir / f"{ch}.csv", is_acc=(ch == "ACC"))
        if fs != WESAD_WRIST_RATES[ch]:
            raise ValueError(f"{folder_id} {ch} expected {WESAD_WRIST_RATES[ch]} Hz, got {fs} Hz")
        raw_channels[ch] = (t0, fs, arr)

    raw_start = max(t0 for t0, _, _ in raw_channels.values())
    raw_end = min(t0 + (len(arr) // fs) for t0, fs, arr in raw_channels.values())
    lbl_start = int(sub_comb["Time(sec)"].min())
    lbl_end = int(sub_comb["Time(sec)"].max()) + 1

    t_start = max(raw_start, lbl_start)
    t_end = min(raw_end, lbl_end)
    if t_end <= t_start:
        raise ValueError(f"{folder_id} has no overlapping interval between E4 signals and labels.")

    signals: Dict[str, np.ndarray] = {}
    for ch, (t0, fs, arr) in raw_channels.items():
        s_idx = (t_start - t0) * fs
        e_idx = (t_end - t0) * fs
        sliced = arr[s_idx:e_idx]
        signals[ch] = sliced / E4_ACC_LSB_PER_G if ch == "ACC" else sliced

    # Reindex to guaranteed contiguous 1 Hz grid over [t_start, t_end)
    lbl_series = sub_comb.set_index("Time(sec)")["Label"]
    aligned_labels = (
        lbl_series.reindex(range(t_start, t_end), fill_value=-1)
        .to_numpy(dtype=np.int64)
    )

    return SubjectData(
        subject_id=f"SP_{folder_id}",
        dataset="StressPredict",
        signals=signals,
        sampling_rates=dict(WESAD_WRIST_RATES),
        labels_1hz=aligned_labels,
        binary_labels_1hz=aligned_labels,
    )


def load_stress_predict_dataset(
    dataset_root: Path | str,
    subjects: Optional[Sequence[str]] = None,
) -> List[SubjectData]:
    """Load Stress-Predict subjects into standardized SubjectData objects."""
    root = Path(dataset_root)
    comb_path = root / "Processed_data" / "Improved_All_Combined_hr_rsp_binary.csv"
    combined_df = pd.read_csv(comb_path, usecols=["Participant", "Time(sec)", "Label"])
    target_subjects = (
        list(subjects) if subjects is not None else list_stress_predict_subjects(root)
    )
    return [
        load_stress_predict_subject(root / "Raw_data" / sid, combined_df=combined_df)
        for sid in target_subjects
    ]
