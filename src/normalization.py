"""Leak-free per-subject baseline normalization utilities.

Supports both raw signal-level normalization (using each subject's resting
baseline segment) and windowed feature-level normalization with short-baseline
std-flooring and z-score clipping.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from src.data_loader import SubjectData

DEFAULT_EPS: float = 1e-8
DEFAULT_CLIP_Z: float = 5.0


@dataclass
class ChannelStats:
    """Mean and standard deviation for a single signal or feature channel."""

    mean: np.ndarray
    std: np.ndarray


@dataclass
class SubjectBaselineScaler:
    """Z-score scaler fit strictly on a subject's resting baseline data."""

    eps: float = DEFAULT_EPS
    stats: Dict[str, ChannelStats] = field(default_factory=dict)

    def fit(self, baseline_signals: Mapping[str, np.ndarray]) -> "SubjectBaselineScaler":
        """Compute per-channel mean and std from resting baseline arrays."""
        fitted: Dict[str, ChannelStats] = {}
        for ch, arr in baseline_signals.items():
            data = np.asarray(arr, dtype=np.float64)
            if len(data) == 0:
                raise ValueError(f"Baseline array for channel '{ch}' is empty.")
            mean = np.nanmean(data, axis=0)
            std = np.nanstd(data, axis=0)
            safe_std = np.where(std < self.eps, 1.0, std)
            fitted[ch] = ChannelStats(mean=mean, std=safe_std)
        self.stats = fitted
        return self

    def transform(self, signals: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Apply fitted baseline z-score normalization to signals."""
        if not self.stats:
            raise RuntimeError("SubjectBaselineScaler must be fit before calling transform.")

        out: Dict[str, np.ndarray] = {}
        for ch, arr in signals.items():
            if ch not in self.stats:
                raise KeyError(f"Channel '{ch}' was not present during fit.")
            data = np.asarray(arr, dtype=np.float64)
            st = self.stats[ch]
            out[ch] = (data - st.mean) / st.std
        return out

    def fit_transform(self, baseline_signals: Mapping[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Fit on baseline signals and return normalized signals."""
        return self.fit(baseline_signals).transform(baseline_signals)


def extract_baseline_slice(
    subject: SubjectData,
    baseline_label: int = 0,
    max_baseline_seconds: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Extract only the resting baseline samples for each channel of a SubjectData."""
    baseline_sec_idx = np.where(subject.binary_labels_1hz == baseline_label)[0]
    if len(baseline_sec_idx) == 0:
        raise ValueError(
            f"Subject '{subject.subject_id}' has no baseline samples (label == {baseline_label})."
        )

    if max_baseline_seconds is not None:
        if max_baseline_seconds <= 0:
            raise ValueError(f"max_baseline_seconds must be positive, got {max_baseline_seconds}")
        baseline_sec_idx = baseline_sec_idx[:max_baseline_seconds]

    baseline_signals: Dict[str, np.ndarray] = {}
    for ch, arr in subject.signals.items():
        rate = subject.sampling_rates[ch]
        offsets = np.arange(rate, dtype=np.int64)
        sample_idx = (baseline_sec_idx[:, None] * rate + offsets[None, :]).ravel()
        baseline_signals[ch] = arr[sample_idx]
    return baseline_signals


def normalize_subject_signals(
    subject: SubjectData,
    baseline_label: int = 0,
    max_baseline_seconds: Optional[int] = None,
    channels: Optional[Iterable[str]] = None,
    eps: float = DEFAULT_EPS,
) -> tuple[SubjectData, SubjectBaselineScaler]:
    """Normalize a subject's signals using only their own baseline segment."""
    baseline_slice = extract_baseline_slice(
        subject,
        baseline_label=baseline_label,
        max_baseline_seconds=max_baseline_seconds,
    )
    target_channels = list(channels) if channels is not None else list(subject.signals.keys())

    scaler = SubjectBaselineScaler(eps=eps)
    scaler.fit({ch: baseline_slice[ch] for ch in target_channels})
    norm_subset = scaler.transform({ch: subject.signals[ch] for ch in target_channels})

    merged_signals = dict(subject.signals)
    merged_signals.update(norm_subset)

    normalized_subject = SubjectData(
        subject_id=subject.subject_id,
        dataset=subject.dataset,
        signals=merged_signals,
        sampling_rates=dict(subject.sampling_rates),
        labels_1hz=subject.labels_1hz,
        binary_labels_1hz=subject.binary_labels_1hz,
    )
    return normalized_subject, scaler


def compute_feature_std_floor(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    subject_col: str = "subject_id",
    label_col: str = "label",
    baseline_label: int = 0,
    factor: float = 0.25,
    eps: float = DEFAULT_EPS,
) -> np.ndarray:
    """Compute a per-feature minimum std floor from training subjects' baselines.

    Uses ``factor * median(per-subject baseline std)`` so short 3-minute user
    calibrations with near-constant skin temperature or EDA cannot blow up z-scores.
    """
    feat_list = list(feature_cols)
    base_df = df[df[label_col] == baseline_label]
    if base_df.empty:
        raise ValueError(f"No baseline rows ({label_col} == {baseline_label}) found.")
    per_subj_std = base_df.groupby(subject_col, sort=False)[feat_list].std(ddof=0)
    med_std = per_subj_std.median(axis=0).to_numpy(dtype=np.float64)
    return np.maximum(factor * med_std, eps)


def normalize_feature_dataframe_by_subject(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    subject_col: str = "subject_id",
    label_col: str = "label",
    baseline_label: int = 0,
    eps: float = DEFAULT_EPS,
    std_floor: Optional[np.ndarray] = None,
    clip_z: Optional[float] = None,
    max_baseline_windows: Optional[int] = None,
) -> pd.DataFrame:
    """Z-score normalize feature columns per subject using only baseline rows.

    Each subject's ``mean`` and ``std`` are computed exclusively from rows where
    ``df[label_col] == baseline_label`` (optionally capped to the first
    ``max_baseline_windows`` baseline rows, e.g. 13 for 3-minute calibration).
    """
    if subject_col not in df.columns or label_col not in df.columns:
        raise KeyError(f"DataFrame must contain '{subject_col}' and '{label_col}' columns.")

    result = df.copy()
    feat_list = list(feature_cols)
    floor_arr = np.asarray(std_floor, dtype=np.float64) if std_floor is not None else None

    for sid, idx in result.groupby(subject_col, sort=False).groups.items():
        sub_df = result.loc[idx]
        base_df = sub_df[sub_df[label_col] == baseline_label]
        if base_df.empty:
            raise ValueError(
                f"Subject '{sid}' has no baseline rows ({label_col} == {baseline_label})."
            )
        if max_baseline_windows is not None:
            base_df = base_df.iloc[:max_baseline_windows]

        mean = base_df[feat_list].mean(axis=0).to_numpy(dtype=np.float64)
        std = base_df[feat_list].std(axis=0, ddof=0).to_numpy(dtype=np.float64)
        if floor_arr is not None:
            safe_std = np.maximum(std, floor_arr)
        else:
            safe_std = np.where(std >= eps, std, 1.0)

        norm_vals = (sub_df[feat_list].to_numpy(dtype=np.float64) - mean) / safe_std
        if clip_z is not None:
            norm_vals = np.clip(norm_vals, -float(clip_z), float(clip_z))
        result.loc[idx, feat_list] = norm_vals

    return result
