"""Unit tests for src/data_loader.py."""

from __future__ import annotations

from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import pytest

from src.data_loader import (
    WESAD_LABEL_RATE,
    WESAD_WRIST_RATES,
    downsample_labels_to_1hz,
    load_stress_predict_dataset,
    load_stress_predict_subject,
    load_wesad_dataset,
    load_wesad_subject,
    map_wesad_labels_to_binary,
)


def test_downsample_labels_to_1hz_majority_vote() -> None:
    sec0 = np.full(WESAD_LABEL_RATE, 1, dtype=np.int64)
    sec1 = np.full(WESAD_LABEL_RATE, 2, dtype=np.int64)
    sec1[:100] = 0  # minority transient samples should lose to majority 2
    labels = np.concatenate([sec0, sec1])

    out = downsample_labels_to_1hz(labels, WESAD_LABEL_RATE)
    assert out.tolist() == [1, 2]


def test_downsample_labels_rejects_short_input() -> None:
    with pytest.raises(ValueError):
        downsample_labels_to_1hz(np.ones(100, dtype=np.int64), WESAD_LABEL_RATE)


def test_map_wesad_labels_to_binary_default_and_extended() -> None:
    labels = np.array([0, 1, 2, 3, 4, 6, 7], dtype=np.int64)

    strict = map_wesad_labels_to_binary(labels, include_amusement_meditation=False)
    assert strict.tolist() == [-1, 0, 1, -1, -1, -1, -1]

    extended = map_wesad_labels_to_binary(labels, include_amusement_meditation=True)
    assert extended.tolist() == [-1, 0, 1, 0, 0, -1, -1]


def test_load_wesad_subject_from_synthetic_pickle(tmp_path: Path) -> None:
    n_sec = 5
    s_dir = tmp_path / "S99"
    s_dir.mkdir()

    labels_700hz = np.concatenate(
        [
            np.full(2 * WESAD_LABEL_RATE, 1, dtype=np.int64),
            np.full(2 * WESAD_LABEL_RATE, 2, dtype=np.int64),
            np.full(1 * WESAD_LABEL_RATE, 0, dtype=np.int64),
        ]
    )
    payload = {
        "subject": "S99",
        "label": labels_700hz,
        "signal": {
            "wrist": {
                "BVP": np.zeros((n_sec * WESAD_WRIST_RATES["BVP"], 1)),
                "EDA": np.ones((n_sec * WESAD_WRIST_RATES["EDA"], 1)),
                "TEMP": np.full((n_sec * WESAD_WRIST_RATES["TEMP"], 1), 32.5),
                "ACC": np.zeros((n_sec * WESAD_WRIST_RATES["ACC"], 3)),
            }
        },
    }
    with (s_dir / "S99.pkl").open("wb") as f:
        pickle.dump(payload, f)

    data = load_wesad_subject(s_dir)
    assert data.subject_id == "S99"
    assert data.dataset == "WESAD"
    assert data.duration_seconds == n_sec
    assert data.signals["BVP"].shape == (n_sec * 64,)
    assert data.signals["EDA"].shape == (n_sec * 4,)
    assert data.signals["TEMP"].shape == (n_sec * 4,)
    assert data.signals["ACC"].shape == (n_sec * 32, 3)
    assert data.binary_labels_1hz.tolist() == [0, 0, 1, 1, -1]


def test_load_real_wesad_s2_if_present() -> None:
    wesad_root = Path(__file__).resolve().parents[1] / "data" / "raw" / "WESAD"
    if not (wesad_root / "S2" / "S2.pkl").exists():
        pytest.skip("Real WESAD S2 dataset not present")

    subjects = load_wesad_dataset(wesad_root, subjects=["S2"])
    assert len(subjects) == 1
    s2 = subjects[0]
    assert s2.subject_id == "S2"
    assert s2.duration_seconds == 6079
    assert (s2.binary_labels_1hz == 0).sum() > 0
    assert (s2.binary_labels_1hz == 1).sum() > 0
    # ACC is normalized from 1/64 g to g (~1.0 g magnitude at rest)
    acc_mag_mean = float(np.linalg.norm(s2.signals["ACC"], axis=1).mean())
    assert 0.8 < acc_mag_mean < 1.2


def test_load_stress_predict_subject_synthetic(tmp_path: Path) -> None:
    s_dir = tmp_path / "S05"
    s_dir.mkdir()
    t0 = 1000
    n_sec = 10

    for ch, rate in WESAD_WRIST_RATES.items():
        if ch == "ACC":
            header = f"{t0},{t0},{t0}\n{rate},{rate},{rate}\n"
            body = "\n".join(["1,2,3"] * (n_sec * rate))
        else:
            header = f"{t0}\n{rate}\n"
            body = "\n".join(["0.5"] * (n_sec * rate))
        (s_dir / f"{ch}.csv").write_text(header + body + "\n", encoding="utf-8")

    # Combined labels start +2s later and run +1s past raw end -> intersection is 8s
    comb_df = pd.DataFrame(
        {
            "Participant": [5] * 9,
            "Time(sec)": list(range(t0 + 2, t0 + 11)),
            "Label": [0, 0, 0, 0, 1, 1, 1, 1, 1],
        }
    )

    sub = load_stress_predict_subject(s_dir, combined_df=comb_df)
    assert sub.subject_id == "SP_S05"
    assert sub.dataset == "StressPredict"
    assert sub.duration_seconds == 8
    assert sub.signals["BVP"].shape == (8 * 64,)
    assert sub.signals["ACC"].shape == (8 * 32, 3)
    assert sub.binary_labels_1hz.tolist() == [0, 0, 0, 0, 1, 1, 1, 1]


def test_load_real_stress_predict_s02_if_present() -> None:
    sp_root = Path(__file__).resolve().parents[2] / "intial-predictreview2"
    if not (sp_root / "Raw_data" / "S02" / "BVP.csv").exists():
        pytest.skip("Real Stress-Predict dataset not present")

    subjects = load_stress_predict_dataset(sp_root, subjects=["S02"])
    assert len(subjects) == 1
    s02 = subjects[0]
    assert s02.subject_id == "SP_S02"
    assert s02.duration_seconds > 3000
    assert (s02.binary_labels_1hz == 0).sum() > 0
    assert (s02.binary_labels_1hz == 1).sum() > 0
