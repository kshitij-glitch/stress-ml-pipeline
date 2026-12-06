"""Cold-start and baseline-calibrated stress inference."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

import joblib
import numpy as np
import pandas as pd

from src.feature_extraction import extract_window_features

DEFAULT_EPS: float = 1e-8
DEFAULT_CLIP_Z: float = 5.0


@dataclass
class BaselineFeatureScaler:
    """Feature-level z-score scaler fit on a user's resting baseline windows.

    Supports an optional population ``std_floor`` and ``clip_z`` safeguard so
    short (e.g., 3-minute) baselines with tiny variance don't explode z-scores.
    """

    feature_cols: list[str]
    eps: float = DEFAULT_EPS
    std_floor: Optional[np.ndarray] = None
    clip_z: Optional[float] = DEFAULT_CLIP_Z
    mean: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))
    std: np.ndarray = field(default_factory=lambda: np.array([], dtype=np.float64))

    def fit(self, baseline_df: pd.DataFrame) -> "BaselineFeatureScaler":
        """Fit per-feature mean and std strictly from resting baseline windows."""
        if baseline_df.empty:
            raise ValueError("Cannot fit BaselineFeatureScaler on an empty DataFrame.")
        missing = [c for c in self.feature_cols if c not in baseline_df.columns]
        if missing:
            raise KeyError(f"Missing feature columns in baseline data: {missing}")

        vals = baseline_df[self.feature_cols].to_numpy(dtype=np.float64)
        self.mean = np.nanmean(vals, axis=0)
        raw_std = np.nanstd(vals, axis=0)
        if self.std_floor is not None:
            floor = np.asarray(self.std_floor, dtype=np.float64)
            self.std = np.maximum(raw_std, floor)
        else:
            self.std = np.where(raw_std < self.eps, 1.0, raw_std)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform feature rows using the user's fitted baseline statistics."""
        if len(self.mean) == 0:
            raise RuntimeError("BaselineFeatureScaler must be fit before transform.")
        missing = [c for c in self.feature_cols if c not in df.columns]
        if missing:
            raise KeyError(f"Missing feature columns in input data: {missing}")

        vals = df[self.feature_cols].to_numpy(dtype=np.float64)
        norm = (vals - self.mean) / self.std
        if self.clip_z is not None:
            norm = np.clip(norm, -float(self.clip_z), float(self.clip_z))
        return norm

    def fit_transform(self, baseline_df: pd.DataFrame) -> np.ndarray:
        """Fit on baseline windows and return normalized feature array."""
        return self.fit(baseline_df).transform(baseline_df)

    def update_ema(self, row_values: np.ndarray, ema_alpha: float) -> None:
        """Gently shift baseline mean toward a quiet resting window via EMA."""
        if len(self.mean) == 0:
            raise RuntimeError("BaselineFeatureScaler must be fit before calling update_ema.")
        if not (0.0 < ema_alpha <= 1.0):
            raise ValueError(f"ema_alpha must be in (0.0, 1.0], got {ema_alpha}")
        self.mean = (1.0 - ema_alpha) * self.mean + ema_alpha * np.asarray(
            row_values, dtype=np.float64
        )


def window_raw_signals(
    signals: Mapping[str, np.ndarray],
    sampling_rates: Mapping[str, int],
    window_sec: int = 60,
    stride_sec: int = 10,
) -> pd.DataFrame:
    """Slice raw unlabeled E4 signals into windowed feature rows."""
    if window_sec <= 0 or stride_sec <= 0:
        raise ValueError("window_sec and stride_sec must be positive.")

    durations = [len(arr) // sampling_rates[ch] for ch, arr in signals.items()]
    if not durations:
        raise ValueError("signals mapping is empty.")
    n_sec = min(durations)
    if n_sec < window_sec:
        raise ValueError(
            f"Recording duration ({n_sec}s) is shorter than window_sec ({window_sec}s)."
        )

    rows = []
    for start in range(0, n_sec - window_sec + 1, stride_sec):
        end = start + window_sec
        win_sig = {
            ch: np.asarray(arr)[start * sampling_rates[ch] : end * sampling_rates[ch]]
            for ch, arr in signals.items()
        }
        feats = extract_window_features(win_sig, dict(sampling_rates))
        row: Dict[str, Any] = {"start_sec": start, "end_sec": end}
        row.update(feats)
        rows.append(row)

    return pd.DataFrame(rows)


def calibrate_user_baseline(
    user_id: str,
    baseline_signals: Mapping[str, np.ndarray],
    sampling_rates: Mapping[str, int],
    feature_cols: Sequence[str],
    user_models_dir: Path | str,
    window_sec: int = 60,
    stride_sec: int = 10,
    std_floor: Optional[np.ndarray] = None,
    clip_z: Optional[float] = DEFAULT_CLIP_Z,
) -> BaselineFeatureScaler:
    """Extract baseline windows for a new user, fit scaler, and save to disk."""
    baseline_df = window_raw_signals(
        baseline_signals,
        sampling_rates=sampling_rates,
        window_sec=window_sec,
        stride_sec=stride_sec,
    )
    scaler = BaselineFeatureScaler(
        feature_cols=list(feature_cols),
        std_floor=std_floor,
        clip_z=clip_z,
    ).fit(baseline_df)

    out_dir = Path(user_models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, out_dir / f"{user_id}_baseline.joblib")
    return scaler


class StressPredictor:
    """Unified inference wrapper supporting global and personalized user models."""

    def __init__(
        self,
        global_model_path: Path | str,
        user_models_dir: Optional[Path | str] = None,
    ) -> None:
        self.global_artifact: Dict[str, Any] = joblib.load(global_model_path)
        self.global_model = self.global_artifact["model"]
        self.feature_cols: list[str] = list(self.global_artifact["feature_cols"])
        self.window_sec: int = int(self.global_artifact.get("window_sec", 60))
        self.stride_sec: int = int(self.global_artifact.get("stride_sec", 10))
        self.std_floor: Optional[np.ndarray] = self.global_artifact.get("std_floor")
        self.clip_z: Optional[float] = self.global_artifact.get("clip_z", DEFAULT_CLIP_Z)
        self.user_models_dir: Optional[Path] = (
            Path(user_models_dir) if user_models_dir is not None else None
        )

    def _load_user_model(self, user_id: Optional[str]) -> tuple[Any, str]:
        if user_id and self.user_models_dir is not None:
            user_path = self.user_models_dir / f"{user_id}.joblib"
            if user_path.exists():
                user_artifact = joblib.load(user_path)
                return user_artifact["model"], "personalized"
        return self.global_model, "global"

    def _load_user_scaler(self, user_id: Optional[str]) -> Optional[BaselineFeatureScaler]:
        if user_id and self.user_models_dir is not None:
            scaler_path = self.user_models_dir / f"{user_id}_baseline.joblib"
            if scaler_path.exists():
                return joblib.load(scaler_path)
        return None

    def calibrate_from_signals(
        self,
        user_id: str,
        baseline_signals: Mapping[str, np.ndarray],
        sampling_rates: Mapping[str, int],
    ) -> BaselineFeatureScaler:
        """Convenience helper using the global model's window, std_floor, and clip_z."""
        if self.user_models_dir is None:
            raise ValueError("user_models_dir must be set on StressPredictor to save calibration.")
        return calibrate_user_baseline(
            user_id=user_id,
            baseline_signals=baseline_signals,
            sampling_rates=sampling_rates,
            feature_cols=self.feature_cols,
            user_models_dir=self.user_models_dir,
            window_sec=self.window_sec,
            stride_sec=self.stride_sec,
            std_floor=self.std_floor,
            clip_z=self.clip_z,
        )

    def predict_features(
        self,
        features_df: pd.DataFrame,
        user_id: Optional[str] = None,
        threshold: float = 0.5,
        assume_normalized: bool = False,
        motion_std_threshold: Optional[float] = 0.15,
        suppress_high_motion: bool = True,
        rolling_ema_alpha: float = 0.02,
        quiet_motion_threshold: float = 0.08,
    ) -> pd.DataFrame:
        """Predict stress probabilities and binary labels from windowed features.

        When ``motion_std_threshold`` is set and raw ``acc_mag_std`` (in g) is
        present, windows exceeding the threshold are flagged via ``is_high_motion``
        and suppressed (``stress_pred = 0``) when ``suppress_high_motion=True``.
        When ``rolling_ema_alpha > 0`` and ``not assume_normalized``, quiet
        sedentary windows (``acc_mag_std <= quiet_motion_threshold``) gently
        update a copy of the user's baseline mean to absorb circadian/post-exercise drift.
        """
        if features_df.empty:
            raise ValueError("features_df is empty.")

        scaler = None if assume_normalized else self._load_user_scaler(user_id)
        if scaler is None and not assume_normalized:
            raise FileNotFoundError(
                f"No calibrated baseline found for user '{user_id}'. "
                "Call calibrate_user_baseline() first or pass assume_normalized=True."
            )

        model, source = self._load_user_model(user_id)
        has_acc = "acc_mag_std" in features_df.columns

        if assume_normalized:
            X = features_df[self.feature_cols].to_numpy(dtype=np.float64)
            probs = model.predict_proba(X)[:, 1]
            high_motion = np.zeros(len(features_df), dtype=bool)
        elif rolling_ema_alpha > 0.0:
            # Causal streaming pass so each window only uses past quiet windows
            stream_scaler = BaselineFeatureScaler(
                feature_cols=list(scaler.feature_cols),
                eps=scaler.eps,
                std_floor=scaler.std_floor,
                clip_z=scaler.clip_z,
                mean=scaler.mean.copy(),
                std=scaler.std.copy(),
            )
            acc_idx = stream_scaler.feature_cols.index("acc_mag_std") if "acc_mag_std" in stream_scaler.feature_cols else None
            raw_vals = features_df[stream_scaler.feature_cols].to_numpy(dtype=np.float64)
            acc_vals = (
                features_df["acc_mag_std"].to_numpy(dtype=np.float64)
                if has_acc
                else np.zeros(len(features_df), dtype=np.float64)
            )
            probs = np.zeros(len(features_df), dtype=np.float64)
            for i in range(len(features_df)):
                z = (raw_vals[i] - stream_scaler.mean) / stream_scaler.std
                if stream_scaler.clip_z is not None:
                    z = np.clip(z, -float(stream_scaler.clip_z), float(stream_scaler.clip_z))
                probs[i] = float(model.predict_proba(z.reshape(1, -1))[0, 1])
                is_quiet = (acc_vals[i] <= quiet_motion_threshold) if (has_acc or acc_idx is not None) else True
                if is_quiet:
                    stream_scaler.update_ema(raw_vals[i], ema_alpha=rolling_ema_alpha)

            high_motion = (
                (acc_vals > motion_std_threshold)
                if (motion_std_threshold is not None and has_acc)
                else np.zeros(len(features_df), dtype=bool)
            )
        else:
            X = scaler.transform(features_df)
            probs = model.predict_proba(X)[:, 1]
            high_motion = (
                (features_df["acc_mag_std"].to_numpy(dtype=np.float64) > motion_std_threshold)
                if (motion_std_threshold is not None and has_acc)
                else np.zeros(len(features_df), dtype=bool)
            )

        preds = (probs >= threshold).astype(np.int64)
        if suppress_high_motion:
            preds = np.where(high_motion, 0, preds)

        out = features_df[[c for c in ("start_sec", "end_sec") if c in features_df.columns]].copy()
        out["stress_prob"] = probs
        out["is_high_motion"] = high_motion
        out["stress_pred"] = preds
        out["model_source"] = source
        return out

    def predict_signals(
        self,
        signals: Mapping[str, np.ndarray],
        sampling_rates: Mapping[str, int],
        user_id: str,
        threshold: float = 0.5,
        motion_std_threshold: Optional[float] = 0.15,
        suppress_high_motion: bool = True,
        rolling_ema_alpha: float = 0.02,
        quiet_motion_threshold: float = 0.08,
    ) -> pd.DataFrame:
        """Window raw wrist signals and return stress predictions for a calibrated user."""
        feat_df = window_raw_signals(
            signals,
            sampling_rates=sampling_rates,
            window_sec=self.window_sec,
            stride_sec=self.stride_sec,
        )
        return self.predict_features(
            feat_df,
            user_id=user_id,
            threshold=threshold,
            motion_std_threshold=motion_std_threshold,
            suppress_high_motion=suppress_high_motion,
            rolling_ema_alpha=rolling_ema_alpha,
            quiet_motion_threshold=quiet_motion_threshold,
        )
