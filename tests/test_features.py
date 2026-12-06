"""Unit tests for src/feature_extraction.py."""

from __future__ import annotations

import numpy as np
import pytest

from src.data_loader import SubjectData
from src.feature_extraction import (
    build_feature_dataset,
    extract_acc_features,
    extract_bvp_features,
    extract_eda_features,
    extract_subject_windows,
    extract_temp_features,
)


def test_extract_bvp_features_recovers_synthetic_heart_rate() -> None:
    fs = 64
    duration_sec = 30
    t = np.arange(duration_sec * fs) / float(fs)
    # 1.0 Hz sine wave -> 60 BPM (exact 64 samples/beat at 64 Hz -> near-zero HRV)
    bvp = np.sin(2.0 * np.pi * 1.0 * t)

    feats = extract_bvp_features(bvp, fs=fs)
    assert np.isclose(feats["hr_mean"], 60.0, atol=2.0)
    assert feats["hrv_rmssd"] < 5.0


def test_extract_bvp_features_handles_flat_signal() -> None:
    feats = extract_bvp_features(np.zeros(64 * 10), fs=64)
    assert feats["hr_mean"] == 0.0
    assert feats["hrv_sdnn"] == 0.0


def test_extract_eda_and_temp_slopes() -> None:
    fs = 4
    t = np.arange(20 * fs) / float(fs)
    eda = 1.0 + 0.2 * t + 0.5 * np.sin(2.0 * np.pi * 0.2 * t)
    temp = 33.0 - 0.05 * t

    eda_feats = extract_eda_features(eda, fs=fs)
    temp_feats = extract_temp_features(temp, fs=fs)

    assert np.isclose(eda_feats["eda_slope"], 0.2, atol=0.05)
    assert eda_feats["eda_peak_count"] >= 2.0
    assert np.isclose(temp_feats["temp_slope"], -0.05, atol=1e-6)


def test_extract_acc_features_magnitude_and_validation() -> None:
    acc = np.tile(np.array([3.0, 4.0, 0.0]), (32, 1))
    feats = extract_acc_features(acc, fs=32)
    assert np.isclose(feats["acc_mag_mean"], 5.0)
    assert np.isclose(feats["acc_energy"], 25.0)
    assert np.isclose(feats["acc_mag_std"], 0.0)

    with pytest.raises(ValueError):
        extract_acc_features(np.zeros((10, 2)), fs=32)


def test_extract_subject_windows_filters_impure_and_transient_windows() -> None:
    # 120s total: 0..59s baseline (0), 60..79s transient (-1), 80..119s stress (1)
    # With window_sec=40, stride_sec=20:
    # [0, 40) -> pure 0 (kept)
    # [20, 60) -> pure 0 (kept)
    # [40, 80) -> 50% 0, 50% -1 (dropped)
    # [60, 100) -> 50% -1, 50% 1 (dropped)
    # [80, 120) -> pure 1 (kept)
    n_sec = 120
    labels = np.concatenate(
        [
            np.zeros(60, dtype=np.int64),
            np.full(20, -1, dtype=np.int64),
            np.ones(40, dtype=np.int64),
        ]
    )
    sub = SubjectData(
        subject_id="S_WIN",
        dataset="WESAD",
        signals={
            "BVP": np.sin(np.linspace(0, 100, n_sec * 64)),
            "EDA": np.linspace(1.0, 2.0, n_sec * 4),
            "TEMP": np.full(n_sec * 4, 32.0),
            "ACC": np.ones((n_sec * 32, 3)),
        },
        sampling_rates={"BVP": 64, "EDA": 4, "TEMP": 4, "ACC": 32},
        labels_1hz=labels,
        binary_labels_1hz=labels,
    )

    df = extract_subject_windows(sub, window_sec=40, stride_sec=20, min_label_purity=0.9)
    assert len(df) == 3
    assert df["label"].tolist() == [0, 0, 1]
    assert df["start_sec"].tolist() == [0, 20, 80]

    pooled = build_feature_dataset([sub], window_sec=40, stride_sec=20)
    assert len(pooled) == 3
