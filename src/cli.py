"""Command-line interface for calibrating, predicting, and personalizing on real-world data.

Accepts either:
  1. A JSON file with keys BVP, EDA, TEMP, ACC (and optional sampling_rates), or
  2. A folder of Empatica E4 CSV files (BVP.csv, EDA.csv, TEMP.csv, ACC.csv).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from src.data_loader import WESAD_WRIST_RATES, _read_e4_csv
from src.predictor import StressPredictor, window_raw_signals
from src.retrain import personalize_user_model
from src.train import train_and_save_global_model

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GLOBAL_MODEL = PROJECT_ROOT / "models" / "global_stress_model.joblib"
DEFAULT_USER_MODELS_DIR = PROJECT_ROOT / "models" / "user_models"


def load_raw_input(
    input_path: Path | str,
    rates_override: Optional[Mapping[str, int]] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
    """Load raw wrist signals + sampling rates from a JSON file or E4 CSV folder."""
    path = Path(input_path)
    if path.is_dir():
        signals: Dict[str, np.ndarray] = {}
        rates: Dict[str, int] = {}
        for ch in WESAD_WRIST_RATES:
            _, fs, arr = _read_e4_csv(path / f"{ch}.csv", is_acc=(ch == "ACC"))
            if ch == "ACC":
                arr = arr / 64.0
            signals[ch] = arr
            rates[ch] = int(rates_override[ch]) if rates_override and ch in rates_override else fs
        return signals, rates

    if path.is_file() and path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        rates = dict(WESAD_WRIST_RATES)
        if "sampling_rates" in payload:
            rates.update({k: int(v) for k, v in payload["sampling_rates"].items()})
        if rates_override:
            rates.update({k: int(v) for k, v in rates_override.items()})

        signals = {}
        for ch in ("BVP", "EDA", "TEMP", "ACC"):
            if ch not in payload:
                raise KeyError(f"JSON input missing required channel '{ch}'.")
            arr = np.asarray(payload[ch], dtype=np.float64)
            if ch == "ACC":
                if arr.ndim != 2 or arr.shape[1] != 3:
                    raise ValueError(f"ACC must have shape (N, 3), got {arr.shape}")
            else:
                arr = arr.ravel()
            signals[ch] = arr
        return signals, rates

    raise ValueError(
        f"Unsupported input path '{path}'. Provide a .json file or an E4 CSV folder."
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Wearable Stress ML Pipeline CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_cal = sub.add_parser("calibrate", help="Calibrate baseline for a user from resting signals")
    p_cal.add_argument("--user-id", required=True)
    p_cal.add_argument("--input", required=True, help="Path to JSON file or E4 CSV folder")
    p_cal.add_argument("--global-model", default=str(DEFAULT_GLOBAL_MODEL))
    p_cal.add_argument("--user-dir", default=str(DEFAULT_USER_MODELS_DIR))

    p_pred = sub.add_parser("predict", help="Predict stress windows for a calibrated user")
    p_pred.add_argument("--user-id", required=True)
    p_pred.add_argument("--input", required=True, help="Path to JSON file or E4 CSV folder")
    p_pred.add_argument("--output", default=None, help="Optional CSV output path")
    p_pred.add_argument("--threshold", type=float, default=0.5)
    p_pred.add_argument("--motion-threshold", type=float, default=0.15)
    p_pred.add_argument("--ema-alpha", type=float, default=0.02)
    p_pred.add_argument("--global-model", default=str(DEFAULT_GLOBAL_MODEL))
    p_pred.add_argument("--user-dir", default=str(DEFAULT_USER_MODELS_DIR))

    p_ret = sub.add_parser("retrain", help="Personalize a user model from labeled feature CSV")
    p_ret.add_argument("--user-id", required=True)
    p_ret.add_argument("--features-csv", required=True, help="CSV with feature columns + 'label'")
    p_ret.add_argument("--global-model", default=str(DEFAULT_GLOBAL_MODEL))
    p_ret.add_argument("--user-dir", default=str(DEFAULT_USER_MODELS_DIR))

    p_tr = sub.add_parser("train", help="Train and benchmark global stress model")
    p_tr.add_argument("--include-stress-predict", action="store_true")
    p_tr.add_argument("--output", default=str(DEFAULT_GLOBAL_MODEL))

    args = parser.parse_args(argv)

    if args.command == "calibrate":
        signals, rates = load_raw_input(args.input)
        predictor = StressPredictor(args.global_model, user_models_dir=args.user_dir)
        predictor.calibrate_from_signals(args.user_id, signals, rates)
        print(f"Calibrated baseline saved for user '{args.user_id}' in {args.user_dir}")
        return 0

    if args.command == "predict":
        signals, rates = load_raw_input(args.input)
        predictor = StressPredictor(args.global_model, user_models_dir=args.user_dir)
        preds = predictor.predict_signals(
            signals,
            rates,
            user_id=args.user_id,
            threshold=args.threshold,
            motion_std_threshold=args.motion_threshold,
            rolling_ema_alpha=args.ema_alpha,
        )
        if args.output:
            Path(args.output).parent.mkdir(parents=True, exist_ok=True)
            preds.to_csv(args.output, index=False)
        print(
            f"Predicted {len(preds)} windows for '{args.user_id}' "
            f"(stressed={int(preds['stress_pred'].sum())}, "
            f"high_motion={int(preds['is_high_motion'].sum())}, "
            f"mean_prob={preds['stress_prob'].mean():.3f})"
        )
        return 0

    if args.command == "retrain":
        df = pd.read_csv(args.features_csv)
        art = personalize_user_model(
            user_id=args.user_id,
            labeled_features_df=df,
            global_model_path=args.global_model,
            user_models_dir=args.user_dir,
        )
        print(
            f"Saved personalized model for '{args.user_id}' "
            f"(alpha={art['alpha']:.2f}, windows={art['n_adaptation_windows']})"
        )
        return 0

    if args.command == "train":
        sp_root = PROJECT_ROOT.parent / "intial-predictreview2" if args.include_stress_predict else None
        art = train_and_save_global_model(
            wesad_root=PROJECT_ROOT / "data" / "raw" / "WESAD",
            stress_predict_root=sp_root,
            model_output_path=args.output,
        )
        print(f"Saved global model '{art['model_name']}' ({art['n_subjects']} subjects) -> {args.output}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
