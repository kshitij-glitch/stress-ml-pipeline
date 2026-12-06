"""FastAPI service for wearable stress calibration, prediction, and personalization."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from src.data_loader import WESAD_WRIST_RATES
from src.predictor import StressPredictor, window_raw_signals
from src.retrain import personalize_user_model

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _get_paths() -> tuple[Path, Path]:
    g_path = Path(os.environ.get("STRESS_GLOBAL_MODEL", PROJECT_ROOT / "models" / "global_stress_model.joblib"))
    u_dir = Path(os.environ.get("STRESS_USER_MODELS_DIR", PROJECT_ROOT / "models" / "user_models"))
    return g_path, u_dir


def _get_predictor() -> StressPredictor:
    g_path, u_dir = _get_paths()
    if not g_path.exists():
        raise HTTPException(status_code=503, detail=f"Global model not found at {g_path}")
    return StressPredictor(global_model_path=g_path, user_models_dir=u_dir)


class SignalPayload(BaseModel):
    """Raw physiological wrist signals (values in physical units: ACC in g)."""

    BVP: List[float]
    EDA: List[float]
    TEMP: List[float]
    ACC: List[List[float]]  # [[x, y, z], ...] in g
    sampling_rates: Dict[str, int] = Field(default_factory=lambda: dict(WESAD_WRIST_RATES))

    def to_numpy(self) -> tuple[Dict[str, np.ndarray], Dict[str, int]]:
        acc = np.asarray(self.ACC, dtype=np.float64)
        if acc.ndim != 2 or acc.shape[1] != 3:
            raise ValueError(f"ACC must have shape (N, 3), got {acc.shape}")
        sigs = {
            "BVP": np.asarray(self.BVP, dtype=np.float64).ravel(),
            "EDA": np.asarray(self.EDA, dtype=np.float64).ravel(),
            "TEMP": np.asarray(self.TEMP, dtype=np.float64).ravel(),
            "ACC": acc,
        }
        return sigs, dict(self.sampling_rates)


class CalibrateRequest(BaseModel):
    user_id: str
    signals: SignalPayload


class PredictRequest(BaseModel):
    user_id: str
    signals: SignalPayload
    threshold: float = 0.5
    motion_std_threshold: Optional[float] = 0.15
    rolling_ema_alpha: float = 0.02


class FeedbackRequest(BaseModel):
    user_id: str
    signals: SignalPayload
    labels_1hz: List[int]  # 0 (non-stress) or 1 (stress) per second


app = FastAPI(title="Wearable Stress Monitoring API", version="1.0.0")


@app.get("/health")
def health() -> Dict[str, object]:
    predictor = _get_predictor()
    return {
        "status": "ok",
        "model_name": predictor.global_artifact.get("model_name", "unknown"),
        "window_sec": predictor.window_sec,
        "stride_sec": predictor.stride_sec,
        "feature_count": len(predictor.feature_cols),
    }


@app.post("/calibrate")
def calibrate(req: CalibrateRequest) -> Dict[str, object]:
    predictor = _get_predictor()
    try:
        sigs, rates = req.signals.to_numpy()
        scaler = predictor.calibrate_from_signals(req.user_id, sigs, rates)
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "status": "calibrated",
        "user_id": req.user_id,
        "features": len(scaler.feature_cols),
    }


@app.post("/predict")
def predict(req: PredictRequest) -> Dict[str, object]:
    predictor = _get_predictor()
    try:
        sigs, rates = req.signals.to_numpy()
        df_out = predictor.predict_signals(
            sigs,
            rates,
            user_id=req.user_id,
            threshold=req.threshold,
            motion_std_threshold=req.motion_std_threshold,
            rolling_ema_alpha=req.rolling_ema_alpha,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "user_id": req.user_id,
        "total_windows": int(len(df_out)),
        "stressed_windows": int(df_out["stress_pred"].sum()),
        "high_motion_windows": int(df_out["is_high_motion"].sum()),
        "mean_stress_prob": float(df_out["stress_prob"].mean()),
        "windows": df_out.to_dict(orient="records"),
    }


@app.post("/feedback")
def feedback(req: FeedbackRequest) -> Dict[str, object]:
    g_path, u_dir = _get_paths()
    predictor = _get_predictor()
    try:
        sigs, rates = req.signals.to_numpy()
        feat_df = window_raw_signals(
            sigs,
            sampling_rates=rates,
            window_sec=predictor.window_sec,
            stride_sec=predictor.stride_sec,
        )
        lbl_arr = np.asarray(req.labels_1hz, dtype=np.int64)
        win_labels = []
        for _, row in feat_df.iterrows():
            seg = lbl_arr[int(row["start_sec"]) : int(row["end_sec"])]
            win_labels.append(int(np.round(seg.mean())) if len(seg) else 0)
        feat_df["label"] = win_labels
        art = personalize_user_model(
            user_id=req.user_id,
            labeled_features_df=feat_df,
            global_model_path=g_path,
            user_models_dir=u_dir,
        )
    except (ValueError, KeyError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "status": "personalized",
        "user_id": req.user_id,
        "alpha": art["alpha"],
        "n_adaptation_windows": art["n_adaptation_windows"],
    }
