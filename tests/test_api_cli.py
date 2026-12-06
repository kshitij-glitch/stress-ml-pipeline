"""Unit tests for src/cli.py and src/api.py."""

from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi.testclient import TestClient
import joblib
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src.api import app
from src.cli import load_raw_input, main as cli_main
from src.data_loader import WESAD_WRIST_RATES
from src.feature_extraction import extract_window_features


def _make_signal_dict(duration_sec: int, hr_hz: float, eda_level: float) -> dict[str, list]:
    t_bvp = np.arange(duration_sec * WESAD_WRIST_RATES["BVP"]) / float(WESAD_WRIST_RATES["BVP"])
    return {
        "BVP": np.sin(2.0 * np.pi * hr_hz * t_bvp).tolist(),
        "EDA": np.full(duration_sec * WESAD_WRIST_RATES["EDA"], eda_level).tolist(),
        "TEMP": np.full(duration_sec * WESAD_WRIST_RATES["TEMP"], 32.5).tolist(),
        "ACC": np.tile([0.0, 0.0, 1.0], (duration_sec * WESAD_WRIST_RATES["ACC"], 1)).tolist(),
    }


def _save_dummy_global(path: Path) -> None:
    sig = _make_signal_dict(60, 1.0, 1.0)
    feats = extract_window_features(
        {k: np.asarray(v, dtype=np.float64) for k, v in sig.items()},
        WESAD_WRIST_RATES,
    )
    fcols = list(feats.keys())
    rng = np.random.default_rng(42)
    X = rng.normal(0.0, 0.5, size=(40, len(fcols)))
    y = np.array([0] * 20 + [1] * 20)
    X[20:, fcols.index("eda_mean")] += 3.0
    X[20:, fcols.index("hr_mean")] += 2.0
    clf = LogisticRegression(random_state=42).fit(X, y)
    joblib.dump(
        {
            "model": clf,
            "model_name": "logreg",
            "feature_cols": fcols,
            "window_sec": 60,
            "stride_sec": 10,
            "std_floor": np.full(len(fcols), 0.1),
            "clip_z": 5.0,
        },
        path,
    )


def test_cli_calibrate_and_predict_json(tmp_path: Path) -> None:
    global_path = tmp_path / "global.joblib"
    user_dir = tmp_path / "users"
    _save_dummy_global(global_path)

    base_json = tmp_path / "base.json"
    base_json.write_text(json.dumps(_make_signal_dict(90, 1.0, 1.0)), encoding="utf-8")

    stress_json = tmp_path / "stress.json"
    stress_json.write_text(json.dumps(_make_signal_dict(80, 1.6, 5.0)), encoding="utf-8")
    out_csv = tmp_path / "preds.csv"

    assert (
        cli_main(
            [
                "calibrate",
                "--user-id",
                "u_cli",
                "--input",
                str(base_json),
                "--global-model",
                str(global_path),
                "--user-dir",
                str(user_dir),
            ]
        )
        == 0
    )
    assert (
        cli_main(
            [
                "predict",
                "--user-id",
                "u_cli",
                "--input",
                str(stress_json),
                "--output",
                str(out_csv),
                "--global-model",
                str(global_path),
                "--user-dir",
                str(user_dir),
            ]
        )
        == 0
    )
    assert out_csv.exists()


def test_cli_load_raw_input_rejects_bad_path(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        load_raw_input(tmp_path / "missing.txt")


def test_fastapi_health_calibrate_predict_feedback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    global_path = tmp_path / "global.joblib"
    user_dir = tmp_path / "users"
    _save_dummy_global(global_path)

    monkeypatch.setenv("STRESS_GLOBAL_MODEL", str(global_path))
    monkeypatch.setenv("STRESS_USER_MODELS_DIR", str(user_dir))

    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    base_sig = _make_signal_dict(80, 1.0, 1.0)
    r_cal = client.post("/calibrate", json={"user_id": "u_api", "signals": base_sig})
    assert r_cal.status_code == 200
    assert r_cal.json()["status"] == "calibrated"

    stress_sig = _make_signal_dict(80, 1.6, 5.0)
    r_pred = client.post("/predict", json={"user_id": "u_api", "signals": stress_sig})
    assert r_pred.status_code == 200
    body = r_pred.json()
    assert body["total_windows"] == 3
    assert body["stressed_windows"] == 3

    # Feedback with both 0 and 1 windows personalizes the user model
    fb_sig = _make_signal_dict(140, 1.2, 2.0)
    fb_labels = [0] * 70 + [1] * 70
    r_fb = client.post(
        "/feedback",
        json={"user_id": "u_api", "signals": fb_sig, "labels_1hz": fb_labels},
    )
    assert r_fb.status_code == 200
    assert r_fb.json()["status"] == "personalized"
    assert (user_dir / "u_api.joblib").exists()
