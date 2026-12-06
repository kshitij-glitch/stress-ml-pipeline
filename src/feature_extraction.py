"""Sliding-window physiological feature extraction for wrist Empatica E4 signals.

Extracts time-domain HRV/PPG, EDA, skin temperature, and accelerometer features
over fixed-length sliding windows aligned with 1 Hz binary stress labels.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt

from src.data_loader import SubjectData


def _linear_slope(y: np.ndarray, fs: int) -> float:
    """Compute OLS linear slope (units per second) for a 1D evenly sampled array."""
    n = len(y)
    if n < 2:
        return 0.0
    t = np.arange(n, dtype=np.float64) / float(fs)
    t_centered = t - t.mean()
    denom = float(np.dot(t_centered, t_centered))
    if denom == 0.0:
        return 0.0
    return float(np.dot(t_centered, y - y.mean()) / denom)


def _bandpass_bvp(bvp: np.ndarray, fs: int, low_hz: float = 0.5, high_hz: float = 5.0) -> np.ndarray:
    """Bandpass filter BVP to isolate cardiac pulse frequencies (30-300 BPM)."""
    if len(bvp) < 32 or fs <= 2.0 * high_hz:
        return bvp
    nyq = 0.5 * fs
    sos = butter(2, [low_hz / nyq, high_hz / nyq], btype="bandpass", output="sos")
    return sosfiltfilt(sos, bvp)


def extract_bvp_features(bvp: np.ndarray, fs: int = 64) -> Dict[str, float]:
    """Extract statistical and heart-rate variability (HRV) features from BVP."""
    arr = np.asarray(bvp, dtype=np.float64).ravel()
    feats: Dict[str, float] = {
        "bvp_mean": float(np.mean(arr)) if len(arr) else 0.0,
        "bvp_std": float(np.std(arr)) if len(arr) else 0.0,
        "hr_mean": 0.0,
        "hr_std": 0.0,
        "hrv_sdnn": 0.0,
        "hrv_rmssd": 0.0,
        "hrv_pnn50": 0.0,
    }
    if len(arr) < fs or feats["bvp_std"] < 1e-8:
        return feats

    filtered = _bandpass_bvp(arr, fs=fs)
    std_f = float(np.std(filtered))
    if std_f < 1e-8:
        return feats

    min_dist = max(1, int(0.35 * fs))  # ~171 BPM upper bound
    peaks, _ = find_peaks(filtered, distance=min_dist, prominence=0.25 * std_f)
    if len(peaks) < 2:
        return feats

    ibis_ms = np.diff(peaks) / float(fs) * 1000.0
    # Keep physiologically plausible inter-beat intervals (40-200 BPM)
    valid_ibis = ibis_ms[(ibis_ms >= 300.0) & (ibis_ms <= 1500.0)]
    if len(valid_ibis) < 2:
        return feats

    hrs = 60000.0 / valid_ibis
    diff_ibis = np.diff(valid_ibis)
    feats["hr_mean"] = float(np.mean(hrs))
    feats["hr_std"] = float(np.std(hrs))
    feats["hrv_sdnn"] = float(np.std(valid_ibis))
    feats["hrv_rmssd"] = float(np.sqrt(np.mean(diff_ibis ** 2)))
    feats["hrv_pnn50"] = float(np.mean(np.abs(diff_ibis) > 50.0))
    return feats


def extract_eda_features(eda: np.ndarray, fs: int = 4) -> Dict[str, float]:
    """Extract tonic/phasic proxy statistics and SCR peak counts from EDA."""
    arr = np.asarray(eda, dtype=np.float64).ravel()
    if len(arr) == 0:
        return {
            "eda_mean": 0.0,
            "eda_std": 0.0,
            "eda_min": 0.0,
            "eda_max": 0.0,
            "eda_range": 0.0,
            "eda_slope": 0.0,
            "eda_diff_mean": 0.0,
            "eda_peak_count": 0.0,
        }

    mean_v = float(np.mean(arr))
    std_v = float(np.std(arr))
    min_v = float(np.min(arr))
    max_v = float(np.max(arr))
    diff_mean = float(np.mean(np.abs(np.diff(arr)))) if len(arr) > 1 else 0.0

    peak_count = 0.0
    if len(arr) >= 3 and std_v > 1e-8:
        peaks, _ = find_peaks(arr, distance=max(1, fs), prominence=0.25 * std_v)
        peak_count = float(len(peaks))

    return {
        "eda_mean": mean_v,
        "eda_std": std_v,
        "eda_min": min_v,
        "eda_max": max_v,
        "eda_range": max_v - min_v,
        "eda_slope": _linear_slope(arr, fs=fs),
        "eda_diff_mean": diff_mean,
        "eda_peak_count": peak_count,
    }


def extract_temp_features(temp: np.ndarray, fs: int = 4) -> Dict[str, float]:
    """Extract skin temperature statistics and linear trend."""
    arr = np.asarray(temp, dtype=np.float64).ravel()
    if len(arr) == 0:
        return {
            "temp_mean": 0.0,
            "temp_std": 0.0,
            "temp_min": 0.0,
            "temp_max": 0.0,
            "temp_slope": 0.0,
        }
    return {
        "temp_mean": float(np.mean(arr)),
        "temp_std": float(np.std(arr)),
        "temp_min": float(np.min(arr)),
        "temp_max": float(np.max(arr)),
        "temp_slope": _linear_slope(arr, fs=fs),
    }


def extract_acc_features(acc: np.ndarray, fs: int = 32) -> Dict[str, float]:
    """Extract motion magnitude and per-axis variability features from 3-axis ACC."""
    arr = np.asarray(acc, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3 or len(arr) == 0:
        raise ValueError(f"Expected ACC shape (N, 3) with N > 0, got {arr.shape}")

    mag = np.linalg.norm(arr, axis=1)
    return {
        "acc_mag_mean": float(np.mean(mag)),
        "acc_mag_std": float(np.std(mag)),
        "acc_mag_max": float(np.max(mag)),
        "acc_energy": float(np.mean(mag ** 2)),
        "acc_x_std": float(np.std(arr[:, 0])),
        "acc_y_std": float(np.std(arr[:, 1])),
        "acc_z_std": float(np.std(arr[:, 2])),
    }


def extract_window_features(
    signals: Dict[str, np.ndarray],
    sampling_rates: Dict[str, int],
) -> Dict[str, float]:
    """Extract combined physiological features for a single synchronized window."""
    features: Dict[str, float] = {}
    features.update(extract_bvp_features(signals["BVP"], fs=sampling_rates["BVP"]))
    features.update(extract_eda_features(signals["EDA"], fs=sampling_rates["EDA"]))
    features.update(extract_temp_features(signals["TEMP"], fs=sampling_rates["TEMP"]))
    features.update(extract_acc_features(signals["ACC"], fs=sampling_rates["ACC"]))
    return features


def extract_subject_windows(
    subject: SubjectData,
    window_sec: int = 60,
    stride_sec: int = 10,
    min_label_purity: float = 0.9,
) -> pd.DataFrame:
    """Slice a SubjectData recording into labeled sliding-window feature rows.

    Windows whose dominant binary label is ``-1`` (transient/ignored) or whose
    label purity is below ``min_label_purity`` are excluded.
    """
    if window_sec <= 0 or stride_sec <= 0:
        raise ValueError("window_sec and stride_sec must be positive integers.")
    if not (0.5 <= min_label_purity <= 1.0):
        raise ValueError("min_label_purity must be in [0.5, 1.0].")

    n_sec = subject.duration_seconds
    rows: List[Dict[str, object]] = []

    for start in range(0, n_sec - window_sec + 1, stride_sec):
        end = start + window_sec
        win_labels = subject.binary_labels_1hz[start:end]
        valid = win_labels[win_labels >= 0]
        if len(valid) == 0:
            continue

        # Majority label among valid samples, but check purity against full window
        n_pos = int(np.sum(win_labels == 1))
        n_neg = int(np.sum(win_labels == 0))
        if n_pos >= n_neg:
            dom_label, dom_count = 1, n_pos
        else:
            dom_label, dom_count = 0, n_neg

        if (dom_count / float(window_sec)) < min_label_purity:
            continue

        win_signals = {
            ch: arr[start * subject.sampling_rates[ch] : end * subject.sampling_rates[ch]]
            for ch, arr in subject.signals.items()
        }
        feats = extract_window_features(win_signals, subject.sampling_rates)
        row: Dict[str, object] = {
            "subject_id": subject.subject_id,
            "dataset": subject.dataset,
            "start_sec": start,
            "end_sec": end,
            "label": dom_label,
        }
        row.update(feats)
        rows.append(row)

    return pd.DataFrame(rows)


def build_feature_dataset(
    subjects: Sequence[SubjectData],
    window_sec: int = 60,
    stride_sec: int = 10,
    min_label_purity: float = 0.9,
) -> pd.DataFrame:
    """Extract and concatenate sliding-window feature DataFrames across subjects."""
    frames = [
        extract_subject_windows(
            sub,
            window_sec=window_sec,
            stride_sec=stride_sec,
            min_label_purity=min_label_purity,
        )
        for sub in subjects
    ]
    non_empty = [f for f in frames if not f.empty]
    if not non_empty:
        return pd.DataFrame()
    return pd.concat(non_empty, ignore_index=True)
