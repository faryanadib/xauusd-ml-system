# XAUUSD ML Prediction System

A production-ready machine learning pipeline for predicting the direction of the next 15-minute XAUUSD (Gold/USD) candle using only price data.

## Architecture

```
┌─────────────────────┐       HTTP POST        ┌──────────────────────┐
│   MetaTrader 5      │  ─────────────────────► │   FastAPI Server     │
│   XAUUSD M15 Chart  │                         │   (localhost:8000)   │
│                      │  ◄───────────────────── │                      │
│   Display Panel:     │       JSON Response     │   1. Parse OHLCV     │
│   ▲ BULLISH 78.5%   │                         │   2. Extract Features│
│   Kill Zone: London  │                         │   3. LightGBM Predict│
│   ✓ MTF Aligned     │                         │   4. Calibrate Prob  │
└─────────────────────┘                         └──────────────────────┘
```

## Features

- **LightGBM** binary classifier with 200+ engineered features
- **CPCV** (Combinatorial Purged K-Fold) validation — 15 unique splits
- **SHAP** feature selection → ~80 most predictive features
- **Isotonic Regression** probability calibration
- **EWMA** sample weights (half-life 180 days)
- **Optuna** hyperparameter tuning
- **FastAPI** REST server for real-time predictions
- **MQL5 Expert Advisor** for MetaTrader 5 chart display
- **Drift detection** via Kolmogorov-Smirnov test

## Performance Optimizations

### Checkpoint System (Feature Building)

Feature building processes data **year-by-year** and saves checkpoints after each year.
If the process crashes or is interrupted, it automatically resumes from the last completed year.

```
data/
├── checkpoints/
│   ├── features_2020.pkl    # ~50k rows
│   ├── features_2021.pkl    # ~50k rows
│   ├── features_2022.pkl
│   ├── features_2023.pkl
│   ├── features_2024.pkl
│   └── features_2025.pkl
└── features.csv             # Final combined output
```

#### Resume Interrupted Feature Building

```bash
# Resume from last checkpoint (default behavior)
python feature_builder.py --resume

# Force rebuild from scratch (deletes all checkpoints)
python feature_builder.py --rebuild

# Validate existing checkpoints
python feature_builder.py --validate-checkpoints
```

#### How Checkpointing Works

1. Data is split by calendar year (2020, 2021, 2022, …)
2. Each year's features are extracted sequentially (time-series order is preserved)
3. After each year completes, a `.pkl` checkpoint is saved
4. On restart with `--resume`, completed years are loaded from disk
5. All yearly DataFrames are combined and post-processed into the final feature matrix

> **Why not parallelize feature extraction?**  
> `extract_features()` requires the full historical context up to each candle.
> Parallelizing across candle times would violate the no-look-ahead contract.
> Checkpointing gives us resilience without sacrificing correctness.

### Multi-Core Training & Tuning

```bash
# Use all CPU cores (default)
python train.py tune --n-jobs -1

# Use 4 cores
python train.py tune --n-jobs 4

# Sequential (debugging)
python train.py baseline --n-jobs 1
```

Parallelization is applied to:
- **Optuna trials**: multiple hyperparameter configurations evaluated simultaneously
- **CPCV folds**: fold evaluation parallelized via `joblib.Parallel`
- **LightGBM**: internal tree-building parallelism (always uses all cores)

### Estimated Processing Times

| Step | 5 Years of Data | Notes |
|------|-----------------|-------|
| Feature building | 30–60 min | Year-by-year with checkpoints |
| Baseline CPCV | 5–15 min | 15 folds, faster with `--n-jobs -1` |
| Optuna tuning (50 trials) | 1–4 hours | Parallelized across trials |
| Final model training | 2–5 min | Single model + calibration |
| SHAP analysis | 3–10 min | Chunked with progress bar |

### Performance Tips

- **Feature building**: If you have 5+ years of data, let the checkpoint system handle it. You can safely Ctrl+C and resume later.
- **Tuning**: Use `--n-jobs -1` to parallelize across Optuna trials for a near-linear speedup.
- **Memory**: Each yearly checkpoint is ~50-100 MB. Ensure sufficient disk space.
- **SSD**: Feature checkpoints benefit significantly from SSD storage.

### Crash Recovery

If feature building crashes mid-year:
1. The completed years are already saved as checkpoints
2. Simply re-run `python feature_builder.py --resume`
3. Only the incomplete year will be reprocessed
4. To validate checkpoint integrity: `python feature_builder.py --validate-checkpoints`
5. To start fresh: `python feature_builder.py --rebuild`

## Quick Start

### 1. Setup Environment

```bash
# Python 3.10+ required
cd xauusd_ml_system
python -m venv venv
source venv/bin/activate   # Linux/Mac
# venv\Scripts\activate    # Windows

pip install -r requirements.txt
```

### 2. Place Your Data

Place your 1-minute XAUUSD CSV in the data directory:

```bash
cp /path/to/your/XAUUSD_1m.csv data/XAUUSD_1m.csv
```

See `data/README_data.md` for format details and MT5 export instructions.

### 3. Training Pipeline

Run in order:

```bash
# Step 1: Prepare features and labels (takes 30-60 min for 5 years of data)
python train.py prepare

# Step 2: Run baseline CPCV to see initial performance
python train.py baseline

# Step 3: (Optional) SHAP feature selection
python -c "
import pandas as pd, lightgbm as lgb, json, config
from shap_analysis import run_shap_selection
X = pd.read_parquet(config.DATA_DIR / 'features.parquet')
y = pd.read_parquet(config.DATA_DIR / 'labels.parquet').squeeze()
params = config.LGBM_BASELINE_PARAMS.copy()
model = lgb.LGBMClassifier(**params)
model.fit(X, y)
selected, imp = run_shap_selection(model, X)
print(f'Selected {len(selected)} features')
"

# Step 4: Optuna hyperparameter tuning (takes 1-4 hours)
python train.py tune

# Step 5: Train final model with best params + calibration
python train.py final
```

### 4. Start Prediction Server

```bash
python server.py
# Server starts at http://localhost:8000
```

### 5. Test with curl

```bash
# Health check
curl http://localhost:8000/health

# Prediction (minimal example — in production, send 500+ bars)
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "bars": [
      {"timestamp": "2024-01-15 09:45:00", "open": 2050.50, "high": 2050.80, "low": 2050.30, "close": 2050.60, "tick_volume": 100},
      {"timestamp": "2024-01-15 09:46:00", "open": 2050.60, "high": 2050.90, "low": 2050.40, "close": 2050.70, "tick_volume": 95}
    ],
    "current_time": "2024-01-15 10:00:00"
  }'
```

Response:
```json
{
  "direction": "BULLISH",
  "confidence": 78.5,
  "raw_prob": 0.8925,
  "signal_active": true,
  "kill_zone": "London",
  "mtf_aligned": true,
  "candle_time": "2024-01-15T10:00:00+00:00",
  "server_time": "2024-01-15T10:00:01.234567"
}
```

### 6. MetaTrader 5 Setup

See `mql5/README_MQL5.md` for detailed MT5 installation instructions.

Quick steps:
1. Copy `mql5/Experts/XAUUSD_Predictor.mq5` → MT5's `MQL5/Experts/`
2. Copy `mql5/Include/*.mqh` → MT5's `MQL5/Include/`
3. Add `http://localhost:8000` to MT5's allowed URLs
4. Compile and attach to XAUUSD M15 chart

## Project Structure

```
xauusd_ml_system/
├── data/                  # Place XAUUSD_1m.csv here
│   ├── checkpoints/       # Year-by-year feature checkpoints
│   └── README_data.md     # Data format guide
├── models/                # Saved model artifacts
│   ├── lgbm_final.txt     # Trained LightGBM model
│   ├── calibrator.pkl     # Isotonic calibrator
│   ├── selected_features.json
│   ├── best_params.json
│   └── shap_importance.csv
├── logs/                  # Prediction & training logs
├── features.py            # Feature extraction (DO NOT MODIFY)
├── config.py              # All configuration & hyperparameters
├── data_loader.py         # CSV loading & validation
├── feature_builder.py     # Feature matrix construction
├── labels.py              # Target label building
├── weights.py             # EWMA sample weights
├── cpcv.py                # CPCV cross-validation
├── train.py               # Training pipeline (baseline/tune/final)
├── calibration.py         # Probability calibration
├── evaluate.py            # Evaluation metrics
├── predict.py             # Production prediction function
├── server.py              # FastAPI REST server
├── monitor.py             # Live monitoring & drift detection
├── shap_analysis.py       # SHAP feature importance
├── plots.py               # Visualization tools
├── requirements.txt       # Python dependencies
├── README.md              # This file
└── mql5/                  # MetaTrader 5 files
    ├── Experts/XAUUSD_Predictor.mq5
    ├── Include/HttpClient.mqh
    ├── Include/JsonParser.mqh
    └── README_MQL5.md
```

## Key Metrics

| Metric | Target | Description |
|--------|--------|-------------|
| Accuracy @ P>75% | 70-78% | Primary metric: accuracy on high-confidence signals |
| Brier Score | < 0.25 | Probability calibration quality |
| AUC | > 0.55 | Discriminative power |
| CPCV Acc Std | < 0.08 | Stability across time periods |

## Monitoring & Retraining

### Live Monitoring

The server logs all predictions to `logs/predictions.csv`. Use the monitor module:

```python
from monitor import LiveMonitor, DriftDetector

monitor = LiveMonitor()
report = monitor.get_report(last_n=200)
print(report)
```

### When to Retrain

- **Monthly**: Recommended schedule (every 1-2 months)
- **Accuracy drop**: Signal accuracy < 52% over 200+ signals
- **Feature drift**: >30% of features show KS statistic > 0.1

### Retraining Steps

```bash
# 1. Update data file with latest 1m data
# 2. Re-run the pipeline
python train.py prepare
python train.py tune      # or just: python train.py final (uses last best params)
python train.py final
# 3. Restart server
python server.py
```

## Configuration

All parameters are in `config.py`. Key settings:

```python
CONFIDENCE_THRESHOLD = 0.75    # Signal threshold
EWMA_HALFLIFE_DAYS = 180       # Sample weight decay
CPCV_N_SPLITS = 6              # CPCV groups
CPCV_K_TEST = 2                # CPCV test groups
OPTUNA_N_TRIALS = 50           # Tuning iterations
```

## Troubleshooting

### "Model not found" error
→ Run the training pipeline first: `python train.py prepare && python train.py final`

### Feature extraction is slow
→ Feature building now uses year-by-year checkpoints. If interrupted, run `python feature_builder.py --resume` to continue from the last completed year.
→ Results are cached both as yearly checkpoints in `data/checkpoints/` and the final combined `data/features.parquet`.

### Server won't start
→ Check port 8000 is free: `lsof -i :8000`
→ Ensure model files exist in `models/`

### MT5 EA shows "Disconnected"
→ Ensure Python server is running
→ Check MT5 WebRequest URL whitelist includes `http://localhost:8000`

### Low accuracy
→ Ensure sufficient training data (3+ years)
→ Run SHAP feature selection to reduce overfitting
→ Check CPCV variance — high variance suggests regime sensitivity

## License

This is a proprietary trading system for personal use.
