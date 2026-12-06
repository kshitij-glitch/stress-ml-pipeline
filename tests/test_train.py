"""Unit tests for src/train.py."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.train import evaluate_loso, get_feature_columns


def test_get_feature_columns_excludes_metadata() -> None:
    df = pd.DataFrame(
        {
            "subject_id": ["S1"],
            "dataset": ["WESAD"],
            "start_sec": [0],
            "end_sec": [60],
            "label": [0],
            "hr_mean": [70.0],
            "eda_mean": [1.5],
        }
    )
    assert get_feature_columns(df) == ["hr_mean", "eda_mean"]


def test_evaluate_loso_separates_subjects_and_computes_metrics() -> None:
    rng = np.random.default_rng(42)
    rows = []
    for sid in ["S1", "S2", "S3"]:
        for label in [0, 1]:
            for _ in range(10):
                rows.append(
                    {
                        "subject_id": sid,
                        "label": label,
                        "f1": float(label * 3.0 + rng.normal(0, 0.2)),
                        "f2": float(label * -2.0 + rng.normal(0, 0.2)),
                    }
                )
    df = pd.DataFrame(rows)
    res = evaluate_loso(df, ["f1", "f2"], LogisticRegression(random_state=42))
    assert res["accuracy"] > 0.95
    assert res["f1"] > 0.95
    assert res["roc_auc"] > 0.95
    assert len(res["per_subject"]) == 3
