"""Unit tests for src/predictor.py and src/retrain.py."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.data_loader import WESAD_WRIST_RATES
from src.feature_extraction import extract_window_features
from src.predictor import (
    BaselineFeatureScaler,
    StressPredictor,
    calibrate_user_baseline,
)
from src.retrain import BlendedStressModel, personalize_user_model


def _make_synthetic_signals(duration_sec: int, hr_hz: float, eda_level: float) -> dict[str, np.ndarray]:
    t_bvp = np.arange(duration_sec * WESAD_WRIST_RATES["BVP"]) / float(WESAD_WRIST_RATES["BVP"])
    return {
        "BVP": np.sin(2.0 * np.pi * hr_hz * t_bvp),
        "EDA": np.full(duration_sec * WESAD_WRIST_RATES["EDA"], eda_level, dtype=np.float64),
        "TEMP": np.full(duration_sec * WESAD_WRIST_RATES["TEMP"], 32.5, dtype=np.float64),
        "ACC": np.ones((duration_sec * WESAD_WRIST_RATES["ACC"], 3), dtype=np.float64),
    }


def _save_dummy_global_model(path: Path, feature_cols: list[str]) -> None:
    rng = np.random.default_rng(42)
    X = rng.normal(0.0, 0.5, size=(60, len(feature_cols)))
    y = np.array([0] * 30 + [1] * 30)
    # Make eda_mean and hr_mean strongly indicative of stress when normalized
    eda_idx = feature_cols.index("eda_mean")
    hr_idx = feature_cols.index("hr_mean")
    X[30:, eda_idx] += 3.0
    X[30:, hr_idx] += 2.0

    clf = LogisticRegression(random_state=42).fit(X, y)
    artifact = {
        "model": clf,
        "model_name": "logreg",
        "feature_cols": feature_cols,
        "window_sec": 60,
        "stride_sec": 10,
    }
    joblib.dump(artifact, path)


def test_calibrate_and_predict_signals_end_to_end(tmp_path: Path) -> None:
    base_sig = _make_synthetic_signals(duration_sec=120, hr_hz=1.0, eda_level=1.0)
    sample_feats = extract_window_features(
        {ch: arr[: 60 * WESAD_WRIST_RATES[ch]] for ch, arr in base_sig.items()},
        WESAD_WRIST_RATES,
    )
    feature_cols = list(sample_feats.keys())

    global_path = tmp_path / "global.joblib"
    user_dir = tmp_path / "user_models"
    _save_dummy_global_model(global_path, feature_cols)

    calibrate_user_baseline(
        user_id="u1",
        baseline_signals=base_sig,
        sampling_rates=WESAD_WRIST_RATES,
        feature_cols=feature_cols,
        user_models_dir=user_dir,
    )

    predictor = StressPredictor(global_path, user_models_dir=user_dir)
    stress_sig = _make_synthetic_signals(duration_sec=80, hr_hz=1.6, eda_level=5.0)
    preds = predictor.predict_signals(stress_sig, WESAD_WRIST_RATES, user_id="u1")

    assert len(preds) == 3  # 80s with 60s window, 10s stride -> starts 0, 10, 20
    assert (preds["model_source"] == "global").all()
    assert (preds["stress_prob"] > 0.7).all()
    assert (preds["stress_pred"] == 1).all()


def test_predict_uncalibrated_user_raises(tmp_path: Path) -> None:
    feature_cols = ["hr_mean", "eda_mean"]
    global_path = tmp_path / "global.joblib"
    _save_dummy_global_model(global_path, feature_cols)

    predictor = StressPredictor(global_path, user_models_dir=tmp_path / "users")
    df = pd.DataFrame({"hr_mean": [0.0], "eda_mean": [0.0]})
    with pytest.raises(FileNotFoundError):
        predictor.predict_features(df, user_id="unknown")


def test_personalize_user_model_and_predictor_uses_it(tmp_path: Path) -> None:
    feature_cols = ["hr_mean", "eda_mean"]
    global_path = tmp_path / "global.joblib"
    user_dir = tmp_path / "user_models"
    _save_dummy_global_model(global_path, feature_cols)

    # Create user adaptation rows where user's personal baseline HR=80, EDA=2
    df = pd.DataFrame(
        {
            "hr_mean": [79.0, 81.0, 79.5, 80.5, 95.0, 96.0, 94.0, 97.0],
            "eda_mean": [1.8, 2.2, 1.9, 2.1, 6.0, 6.5, 5.8, 6.2],
            "label": [0, 0, 0, 0, 1, 1, 1, 1],
        }
    )

    artifact = personalize_user_model(
        user_id="u_pers",
        labeled_features_df=df,
        global_model_path=global_path,
        user_models_dir=user_dir,
    )
    assert isinstance(artifact["model"], BlendedStressModel)
    assert (user_dir / "u_pers.joblib").exists()
    assert (user_dir / "u_pers_baseline.joblib").exists()

    predictor = StressPredictor(global_path, user_models_dir=user_dir)
    out = predictor.predict_features(df, user_id="u_pers")
    assert (out["model_source"] == "personalized").all()
    assert out["stress_pred"].tolist() == [0, 0, 0, 0, 1, 1, 1, 1]


def test_scaler_requires_fit_and_applies_floor_and_clip() -> None:
    scaler = BaselineFeatureScaler(feature_cols=["a"])
    with pytest.raises(RuntimeError):
        scaler.transform(pd.DataFrame({"a": [1.0]}))

    bounded = BaselineFeatureScaler(
        feature_cols=["a"], std_floor=np.array([0.5]), clip_z=4.0
    ).fit(pd.DataFrame({"a": [10.0, 10.01]}))
    out = bounded.transform(pd.DataFrame({"a": [20.0]}))
    assert np.isclose(out[0, 0], 4.0)


def test_motion_gate_suppresses_high_acc_false_positives(tmp_path: Path) -> None:
    feature_cols = ["hr_mean", "eda_mean", "acc_mag_std"]
    global_path = tmp_path / "global.joblib"
    user_dir = tmp_path / "user_models"
    _save_dummy_global_model(global_path, feature_cols)

    base_df = pd.DataFrame(
        {
            "hr_mean": [65.0, 67.0, 66.0],
            "eda_mean": [1.0, 1.2, 1.1],
            "acc_mag_std": [0.01, 0.02, 0.015],
        }
    )
    scaler = BaselineFeatureScaler(feature_cols=feature_cols).fit(base_df)
    user_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, user_dir / "u_motion_baseline.joblib")

    predictor = StressPredictor(global_path, user_models_dir=user_dir)
    test_df = pd.DataFrame(
        {
            "hr_mean": [95.0, 95.0],
            "eda_mean": [5.0, 5.0],
            "acc_mag_std": [0.02, 0.25],  # row 0 sedentary stress, row 1 active motion
        }
    )
    out = predictor.predict_features(test_df, user_id="u_motion", motion_std_threshold=0.15)
    assert out["is_high_motion"].tolist() == [False, True]
    assert out["stress_pred"].tolist() == [1, 0]


def test_rolling_ema_adapts_to_gradual_drift(tmp_path: Path) -> None:
    feature_cols = ["hr_mean", "eda_mean", "acc_mag_std"]
    global_path = tmp_path / "global.joblib"
    user_dir = tmp_path / "user_models"
    _save_dummy_global_model(global_path, feature_cols)

    base_df = pd.DataFrame(
        {
            "hr_mean": [65.0, 66.0, 67.0],
            "eda_mean": [1.0, 1.1, 1.2],
            "acc_mag_std": [0.01, 0.01, 0.01],
        }
    )
    scaler = BaselineFeatureScaler(
        feature_cols=feature_cols, std_floor=np.array([1.0, 0.2, 0.01])
    ).fit(base_df)
    user_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, user_dir / "u_drift_baseline.joblib")

    predictor = StressPredictor(global_path, user_models_dir=user_dir)
    # 60 quiet elevated windows (e.g., post-lunch working) -> EMA should absorb drift
    drift_df = pd.DataFrame(
        {
            "hr_mean": np.full(60, 75.0),
            "eda_mean": np.full(60, 2.5),
            "acc_mag_std": np.full(60, 0.02),
        }
    )
    out_static = predictor.predict_features(drift_df, user_id="u_drift", rolling_ema_alpha=0.0)
    out_ema = predictor.predict_features(drift_df, user_id="u_drift", rolling_ema_alpha=0.05)

    assert out_ema["stress_prob"].iloc[-1] < out_static["stress_prob"].iloc[-1]
    assert out_ema["stress_pred"].iloc[-1] == 0
