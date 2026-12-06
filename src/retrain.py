"""Per-user model personalization and incremental retraining."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.predictor import BaselineFeatureScaler


class BlendedStressModel:
    """Convex probability blend between the global model and a user-adapted head."""

    def __init__(self, global_model: Any, user_model: Any, alpha: float) -> None:
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"alpha must be in [0.0, 1.0], got {alpha}")
        self.global_model = global_model
        self.user_model = user_model
        self.alpha = float(alpha)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p_global = self.global_model.predict_proba(X)
        p_user = self.user_model.predict_proba(X)
        return (1.0 - self.alpha) * p_global + self.alpha * p_user

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)[:, 1]
        return (probs >= 0.5).astype(np.int64)


def personalize_user_model(
    user_id: str,
    labeled_features_df: pd.DataFrame,
    global_model_path: Path | str,
    user_models_dir: Path | str,
    baseline_scaler: Optional[BaselineFeatureScaler] = None,
    max_alpha: float = 0.6,
    ramp_samples: int = 40,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Adapt the global stress model for a specific user using labeled windows.

    If ``baseline_scaler`` is not supplied, loads ``<user_id>_baseline.joblib``
    when present or fits one strictly from the ``label == 0`` baseline rows of
    ``labeled_features_df``.
    """
    if "label" not in labeled_features_df.columns:
        raise KeyError("labeled_features_df must contain a 'label' column.")

    y = labeled_features_df["label"].to_numpy(dtype=np.int64)
    if len(np.unique(y)) < 2:
        raise ValueError(
            "Need both non-stress (0) and stress (1) windows to personalize a user model."
        )

    global_artifact = joblib.load(global_model_path)
    feature_cols = list(global_artifact["feature_cols"])
    global_model = global_artifact["model"]

    out_dir = Path(user_models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    scaler_path = out_dir / f"{user_id}_baseline.joblib"

    if baseline_scaler is None:
        if scaler_path.exists():
            baseline_scaler = joblib.load(scaler_path)
        else:
            base_rows = labeled_features_df[labeled_features_df["label"] == 0]
            baseline_scaler = BaselineFeatureScaler(
                feature_cols=feature_cols,
                std_floor=global_artifact.get("std_floor"),
                clip_z=global_artifact.get("clip_z", 5.0),
            ).fit(base_rows)
            joblib.dump(baseline_scaler, scaler_path)

    X_norm = baseline_scaler.transform(labeled_features_df)

    user_head = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=0.5,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            ),
        ]
    )
    user_head.fit(X_norm, y)

    alpha = min(float(max_alpha), len(labeled_features_df) / float(ramp_samples))
    blended = BlendedStressModel(global_model=global_model, user_model=user_head, alpha=alpha)

    user_artifact = {
        "user_id": user_id,
        "model": blended,
        "feature_cols": feature_cols,
        "alpha": alpha,
        "n_adaptation_windows": int(len(labeled_features_df)),
        "label_counts": {int(k): int(v) for k, v in pd.Series(y).value_counts().items()},
        "global_model_name": global_artifact.get("model_name", "unknown"),
    }
    model_path = out_dir / f"{user_id}.joblib"
    joblib.dump(user_artifact, model_path)
    return user_artifact
