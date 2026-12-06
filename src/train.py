"""Global stress model training and multi-angle LOSO benchmarking."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from src.data_loader import load_stress_predict_dataset, load_wesad_dataset
from src.feature_extraction import build_feature_dataset
from src.normalization import (
    DEFAULT_CLIP_Z,
    compute_feature_std_floor,
    normalize_feature_dataframe_by_subject,
)

try:
    from xgboost import XGBClassifier
except Exception:  # pragma: no cover - e.g. missing libomp on macOS
    XGBClassifier = None  # type: ignore[assignment]

METADATA_COLS = ("subject_id", "dataset", "start_sec", "end_sec", "label")
DEFAULT_RANDOM_STATE = 42


def get_feature_columns(df: pd.DataFrame) -> List[str]:
    """Return ordered feature column names excluding metadata/label columns."""
    return [c for c in df.columns if c not in METADATA_COLS]


def build_candidate_models(random_state: int = DEFAULT_RANDOM_STATE) -> Dict[str, Any]:
    """Create candidate classifiers with pinned random seeds."""
    models: Dict[str, Any] = {
        "logreg": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "rf": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
        ),
        "hist_gb": HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=4,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=random_state,
        ),
    }
    if XGBClassifier is not None:
        models["xgb"] = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1,
        )
    return models


def _fit_with_balanced_weights(estimator: Any, X: np.ndarray, y: np.ndarray) -> Any:
    """Fit estimator; pass balanced sample weights for XGBoost."""
    clf = clone(estimator)
    if XGBClassifier is not None and isinstance(clf, XGBClassifier):
        weights = compute_sample_weight("balanced", y)
        clf.fit(X, y, sample_weight=weights)
    else:
        clf.fit(X, y)
    return clf


def evaluate_loso(
    df: pd.DataFrame,
    feature_cols: Sequence[str],
    estimator: Any,
    test_max_baseline_windows: Optional[int] = None,
    std_floor_factor: float = 0.25,
    clip_z: Optional[float] = DEFAULT_CLIP_Z,
) -> Dict[str, Any]:
    """Run leak-free Leave-One-Subject-Out cross-validation.

    When ``df`` contains unnormalized raw features (recommended), each fold:
      1. Computes ``std_floor`` strictly from training subjects' baselines.
      2. Normalizes training subjects per-subject with ``std_floor`` and ``clip_z``.
      3. Normalizes the held-out test subject using only their own baseline
         (optionally capped to ``test_max_baseline_windows``, e.g., 13 windows
         for 3-minute onboarding) and drops those calibration windows from evaluation.
    """
    feat_list = list(feature_cols)
    groups = df["subject_id"].to_numpy()
    logo = LeaveOneGroupOut()

    oof_true: List[int] = []
    oof_preds: List[int] = []
    oof_probs: List[float] = []
    per_subject: List[Dict[str, Any]] = []

    for train_idx, test_idx in logo.split(df, df["label"], groups=groups):
        tr_raw = df.iloc[train_idx]
        te_raw = df.iloc[test_idx]
        sid = str(te_raw["subject_id"].iloc[0])

        std_floor = compute_feature_std_floor(
            tr_raw, feat_list, factor=std_floor_factor
        )
        tr_norm = normalize_feature_dataframe_by_subject(
            tr_raw, feat_list, std_floor=std_floor, clip_z=clip_z
        )
        te_norm = normalize_feature_dataframe_by_subject(
            te_raw,
            feat_list,
            std_floor=std_floor,
            clip_z=clip_z,
            max_baseline_windows=test_max_baseline_windows,
        )

        # Exclude the calibration windows themselves when simulating 3-min onboarding
        if test_max_baseline_windows is not None:
            cal_idx = te_raw[te_raw["label"] == 0].iloc[:test_max_baseline_windows].index
            te_eval = te_norm.drop(index=cal_idx)
        else:
            te_eval = te_norm

        X_tr = tr_norm[feat_list].to_numpy(dtype=np.float64)
        y_tr = tr_norm["label"].to_numpy(dtype=np.int64)
        clf = _fit_with_balanced_weights(estimator, X_tr, y_tr)

        X_te = te_eval[feat_list].to_numpy(dtype=np.float64)
        y_te = te_eval["label"].to_numpy(dtype=np.int64)
        preds = clf.predict(X_te)
        probs = clf.predict_proba(X_te)[:, 1]

        oof_true.extend(y_te.tolist())
        oof_preds.extend(preds.tolist())
        oof_probs.extend(probs.tolist())

        per_subject.append(
            {
                "subject_id": sid,
                "n_windows": int(len(y_te)),
                "accuracy": float(accuracy_score(y_te, preds)),
                "f1": float(f1_score(y_te, preds, zero_division=0)),
                "roc_auc": (
                    float(roc_auc_score(y_te, probs))
                    if len(np.unique(y_te)) == 2
                    else float("nan")
                ),
            }
        )

    y_arr = np.asarray(oof_true, dtype=np.int64)
    p_arr = np.asarray(oof_preds, dtype=np.int64)
    pr_arr = np.asarray(oof_probs, dtype=np.float64)

    return {
        "accuracy": float(accuracy_score(y_arr, p_arr)),
        "f1": float(f1_score(y_arr, p_arr, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_arr, pr_arr)),
        "mean_subject_f1": float(np.mean([s["f1"] for s in per_subject])),
        "per_subject": per_subject,
    }


def train_and_save_global_model(
    wesad_root: Path | str | None,
    model_output_path: Path | str,
    processed_csv_path: Path | str | None = None,
    stress_predict_root: Path | str | None = None,
    window_sec: int = 60,
    stride_sec: int = 10,
    min_label_purity: float = 0.9,
    include_amusement_meditation: bool = True,
    test_max_baseline_windows: Optional[int] = 13,
    std_floor_factor: float = 0.25,
    clip_z: Optional[float] = DEFAULT_CLIP_Z,
    random_state: int = DEFAULT_RANDOM_STATE,
    model_selector: Callable[[int], Dict[str, Any]] = build_candidate_models,
) -> Dict[str, Any]:
    """Load WESAD and/or Stress-Predict, benchmark 3-min LOSO, and save best model."""
    subjects = []
    if wesad_root is not None:
        subjects.extend(
            load_wesad_dataset(
                wesad_root,
                include_amusement_meditation=include_amusement_meditation,
            )
        )
    if stress_predict_root is not None:
        subjects.extend(load_stress_predict_dataset(stress_predict_root))
    if not subjects:
        raise ValueError("At least one of wesad_root or stress_predict_root must be provided.")
    raw_df = build_feature_dataset(
        subjects,
        window_sec=window_sec,
        stride_sec=stride_sec,
        min_label_purity=min_label_purity,
    )
    if raw_df.empty:
        raise RuntimeError("No valid windows extracted from WESAD dataset.")

    if processed_csv_path is not None:
        csv_path = Path(processed_csv_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        raw_df.to_csv(csv_path, index=False)

    feature_cols = get_feature_columns(raw_df)
    candidates = model_selector(random_state)

    results_3m: Dict[str, Dict[str, Any]] = {}
    for name, est in candidates.items():
        results_3m[name] = evaluate_loso(
            raw_df,
            feature_cols,
            est,
            test_max_baseline_windows=test_max_baseline_windows,
            std_floor_factor=std_floor_factor,
            clip_z=clip_z,
        )

    best_name = max(results_3m, key=lambda k: results_3m[k]["f1"])
    results_full_best = evaluate_loso(
        raw_df,
        feature_cols,
        candidates[best_name],
        test_max_baseline_windows=None,
        std_floor_factor=std_floor_factor,
        clip_z=clip_z,
    )

    std_floor_all = compute_feature_std_floor(
        raw_df, feature_cols, factor=std_floor_factor
    )
    norm_all = normalize_feature_dataframe_by_subject(
        raw_df, feature_cols, std_floor=std_floor_all, clip_z=clip_z
    )
    X_all = norm_all[feature_cols].to_numpy(dtype=np.float64)
    y_all = norm_all["label"].to_numpy(dtype=np.int64)
    best_model = _fit_with_balanced_weights(candidates[best_name], X_all, y_all)

    artifact = {
        "model": best_model,
        "model_name": best_name,
        "feature_cols": feature_cols,
        "std_floor": std_floor_all,
        "clip_z": clip_z,
        "include_amusement_meditation": include_amusement_meditation,
        "window_sec": window_sec,
        "stride_sec": stride_sec,
        "min_label_purity": min_label_purity,
        "random_state": random_state,
        "n_subjects": int(raw_df["subject_id"].nunique()),
        "n_windows": int(len(raw_df)),
        "label_counts": {int(k): int(v) for k, v in raw_df["label"].value_counts().items()},
        "loso_3min_results": {
            k: {m: v for m, v in res.items() if m != "per_subject"}
            for k, res in results_3m.items()
        },
        "best_full_baseline_loso": {
            m: v for m, v in results_full_best.items() if m != "per_subject"
        },
        "best_per_subject": results_3m[best_name]["per_subject"],
    }

    out_path = Path(model_output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, out_path)
    return artifact


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    summary = train_and_save_global_model(
        wesad_root=project_root / "data" / "raw" / "WESAD",
        model_output_path=project_root / "models" / "global_stress_model.joblib",
        processed_csv_path=project_root / "data" / "processed" / "wesad_features_60s_extended.csv",
    )
    print(
        f"Trained on {summary['n_subjects']} subjects, {summary['n_windows']} windows "
        f"(labels: {summary['label_counts']}, include_amusement_meditation={summary['include_amusement_meditation']})"
    )
    print(f"Selected best model (3-min baseline LOSO): {summary['model_name']}")
    for m_name, metrics in summary["loso_3min_results"].items():
        print(
            f"  {m_name:8s} -> acc={metrics['accuracy']:.4f}, "
            f"f1={metrics['f1']:.4f}, roc_auc={metrics['roc_auc']:.4f}, "
            f"mean_subj_f1={metrics['mean_subject_f1']:.4f}"
        )
    fb = summary["best_full_baseline_loso"]
    print(
        f"Full-baseline LOSO ({summary['model_name']}): "
        f"acc={fb['accuracy']:.4f}, f1={fb['f1']:.4f}, roc_auc={fb['roc_auc']:.4f}"
    )
