# Wearable Stress Monitoring ML Pipeline

Modular, leak-free Python pipeline for wearable stress detection using wrist Empatica E4 signals (`BVP`, `EDA`, `TEMP`, `ACC`) across `WESAD`, `Stress-Predict`, and `PPG_FieldStudy`.

## Architecture
- `src/data_loader.py` — Standardized loaders for `WESAD` and `Stress-Predict`, harmonizing wrist `ACC` to `g` and labels to 1 Hz.
- `src/normalization.py` — Leak-free per-subject baseline z-score normalization with training-fold `std_floor` and `clip_z=5.0`.
- `src/feature_extraction.py` — 60s sliding-window (10s stride) extraction of 27 HRV, EDA, skin temperature, and accelerometer features.
- `src/train.py` — Leave-One-Subject-Out (LOSO) training and evaluation (`LogisticRegression`, `RandomForest`, `HistGradientBoosting`, `XGBoost`).
- `src/predictor.py` — New-user 3-minute calibration, `0.15 g` motion-artifact gating, and causal rolling EMA baseline adaptation (`alpha=0.02`).
- `src/retrain.py` — Regularized per-user fine-tuning via `BlendedStressModel`.
- `src/cli.py` & `src/api.py` — CLI and FastAPI inference/personalization endpoints.

## Quickstart

### 1. Run Tests
```bash
.venv/bin/python -m pytest tests/ -v
```

### 2. Train Global Model (WESAD LOSO)
```bash
.venv/bin/python -m src.train
```

### 3. CLI Usage (JSON or Empatica E4 CSV folder)
```bash
# Calibrate a new user from 3+ min resting baseline
.venv/bin/python -m src.cli calibrate --user-id user1 --input path/to/baseline.json

# Predict stress windows (with 0.15g motion gate + rolling EMA baseline)
.venv/bin/python -m src.cli predict --user-id user1 --input path/to/session.json --output preds.csv
```

### 4. FastAPI Service
```bash
.venv/bin/uvicorn src.api:app --host 0.0.0.0 --port 8000
```
Endpoints: `GET /health`, `POST /calibrate`, `POST /predict`, `POST /feedback`.
