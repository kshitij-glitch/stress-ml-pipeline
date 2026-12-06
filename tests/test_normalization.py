"""Unit tests for src/normalization.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data_loader import SubjectData
from src.normalization import (
    SubjectBaselineScaler,
    compute_feature_std_floor,
    extract_baseline_slice,
    normalize_feature_dataframe_by_subject,
    normalize_subject_signals,
)


def _make_dummy_subject() -> SubjectData:
    # 4 seconds total: 2s baseline (label=0), 2s stress (label=1)
    # EDA @ 4 Hz: baseline = [1, 3, 1, 3, 1, 3, 1, 3] (mean=2, std=1)
    #             stress   = [10, 10, ...] -> normalized should be (10 - 2)/1 = 8.0
    eda_base = np.array([1.0, 3.0, 1.0, 3.0, 1.0, 3.0, 1.0, 3.0])
    eda_stress = np.full(8, 10.0)
    eda = np.concatenate([eda_base, eda_stress])

    bvp = np.zeros(4 * 64, dtype=np.float64)  # constant channel -> std=0 guard
    temp = np.full(4 * 4, 33.0, dtype=np.float64)
    acc = np.ones((4 * 32, 3), dtype=np.float64)

    labels_1hz = np.array([1, 1, 2, 2], dtype=np.int64)
    binary_labels_1hz = np.array([0, 0, 1, 1], dtype=np.int64)

    return SubjectData(
        subject_id="S_TEST",
        dataset="WESAD",
        signals={"BVP": bvp, "EDA": eda, "TEMP": temp, "ACC": acc},
        sampling_rates={"BVP": 64, "EDA": 4, "TEMP": 4, "ACC": 32},
        labels_1hz=labels_1hz,
        binary_labels_1hz=binary_labels_1hz,
    )


def test_scaler_fit_transform_and_zero_std_guard() -> None:
    scaler = SubjectBaselineScaler()
    base = {"x": np.array([2.0, 4.0, 2.0, 4.0]), "const": np.array([5.0, 5.0, 5.0])}
    norm = scaler.fit_transform(base)

    assert np.allclose(norm["x"].mean(), 0.0)
    assert np.allclose(norm["x"].std(), 1.0)
    assert np.allclose(norm["const"], np.zeros(3))


def test_scaler_raises_when_unfit_or_empty() -> None:
    scaler = SubjectBaselineScaler()
    with pytest.raises(RuntimeError):
        scaler.transform({"x": np.array([1.0])})
    with pytest.raises(ValueError):
        scaler.fit({"x": np.array([])})


def test_normalize_subject_signals_uses_only_baseline_no_leakage() -> None:
    sub = _make_dummy_subject()
    norm_sub, scaler = normalize_subject_signals(sub)

    # Baseline EDA had mean=2, std=1; stress EDA was 10 -> should be 8.0 regardless of stress values
    assert np.allclose(norm_sub.signals["EDA"][:8].mean(), 0.0)
    assert np.allclose(norm_sub.signals["EDA"][8:], 8.0)
    assert np.allclose(norm_sub.signals["BVP"], 0.0)
    assert "EDA" in scaler.stats


def test_extract_baseline_slice_respects_max_seconds() -> None:
    sub = _make_dummy_subject()
    sl = extract_baseline_slice(sub, max_baseline_seconds=1)
    assert len(sl["EDA"]) == 4
    assert len(sl["BVP"]) == 64


def test_normalize_subject_raises_without_baseline() -> None:
    sub = _make_dummy_subject()
    no_base = SubjectData(
        subject_id="S_NO_BASE",
        dataset="WESAD",
        signals=sub.signals,
        sampling_rates=sub.sampling_rates,
        labels_1hz=np.array([2, 2, 2, 2]),
        binary_labels_1hz=np.array([1, 1, 1, 1]),
    )
    with pytest.raises(ValueError):
        normalize_subject_signals(no_base)


def test_normalize_feature_dataframe_by_subject_is_isolated() -> None:
    df = pd.DataFrame(
        {
            "subject_id": ["S1", "S1", "S1", "S2", "S2", "S2"],
            "label": [0, 0, 1, 0, 0, 1],
            "eda_mean": [1.0, 3.0, 9.0, 10.0, 14.0, 22.0],
        }
    )
    out = normalize_feature_dataframe_by_subject(df, feature_cols=["eda_mean"])

    # S1 baseline: mean=2, std=1 -> stress=9 -> (9-2)/1 = 7.0
    assert np.isclose(out.loc[2, "eda_mean"], 7.0)
    # S2 baseline: mean=12, std=2 -> stress=22 -> (22-12)/2 = 5.0
    assert np.isclose(out.loc[5, "eda_mean"], 5.0)


def test_std_floor_and_clip_prevent_short_baseline_explosion() -> None:
    df = pd.DataFrame(
        {
            "subject_id": ["S1", "S1", "S1", "S2", "S2", "S2"],
            "label": [0, 0, 1, 0, 0, 1],
            # S1 has normal baseline std=2.0; S2 has tiny 3-min std=0.01
            "temp_mean": [32.0, 36.0, 35.0, 33.0, 33.02, 35.0],
        }
    )
    floor = compute_feature_std_floor(df[df["subject_id"] == "S1"], ["temp_mean"], factor=0.25)
    assert np.isclose(floor[0], 0.5)

    out = normalize_feature_dataframe_by_subject(
        df, ["temp_mean"], std_floor=floor, clip_z=5.0
    )
    assert out["temp_mean"].abs().max() <= 5.0
