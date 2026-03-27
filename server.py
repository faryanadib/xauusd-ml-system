"""
FastAPI Prediction Server
=========================
REST API for XAUUSD 15-minute direction predictions.

Endpoints:
    POST /predict  – accepts raw 1m OHLCV JSON, returns prediction
    GET  /health   – health check

Usage:
    uvicorn server:app --host 0.0.0.0 --port 8000
"""

import csv
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, validator

import config

# =========================================================================
# Logging
# =========================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(config.LOGS_DIR / "server.log"),
    ],
)
logger = logging.getLogger(__name__)

# =========================================================================
# FastAPI app
# =========================================================================
app = FastAPI(
    title="XAUUSD ML Prediction Server",
    version="1.0.0",
    description="Predicts next 15-minute XAUUSD candle direction from raw 1m OHLCV data.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# =========================================================================
# Request / Response models
# =========================================================================

class OHLCVBar(BaseModel):
    """Single 1-minute OHLCV bar."""
    timestamp: str
    open: float
    high: float
    low: float
    close: float
    tick_volume: float = 0.0


class PredictRequest(BaseModel):
    """Prediction request payload."""
    bars: List[OHLCVBar] = Field(
        ...,
        description="List of 1-minute OHLCV bars (at least 500).",
        min_length=100,
    )
    current_time: str = Field(
        ...,
        description="ISO-format timestamp of the candle open to predict.",
    )
    timeframe: str = Field(
        default="15m",
        description="Timeframe to predict for (1m, 15m, 1h, 4h, 1D).",
    )

    @validator("bars")
    def validate_bar_count(cls, v):
        if len(v) > config.MAX_REQUEST_BARS:
            raise ValueError(
                f"Too many bars ({len(v)}). Maximum is {config.MAX_REQUEST_BARS}."
            )
        return v


class PredictResponse(BaseModel):
    """Prediction response."""
    direction: str
    confidence: float
    raw_prob: float
    prob_bullish: float = 0.0
    prob_range: float = 0.0
    prob_bearish: float = 0.0
    signal_active: bool
    kill_zone: str
    mtf_aligned: bool
    candle_time: str
    timeframe: str = "15m"
    server_time: str


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    server_time: str


# =========================================================================
# Prediction logic (lazy-loaded)
# =========================================================================

_predictor_ready = False


def _ensure_predictor():
    """Lazy-load the prediction module and model artifacts."""
    global _predictor_ready
    if not _predictor_ready:
        from predict import _load_artifacts
        _load_artifacts()
        _predictor_ready = True
        logger.info("Prediction artifacts loaded successfully.")


# =========================================================================
# Prediction logging
# =========================================================================

def _log_prediction(request: PredictRequest, response: dict):
    """Append prediction to CSV log."""
    log_path = config.PREDICTION_LOG
    file_exists = log_path.exists()

    row = {
        "server_time": datetime.utcnow().isoformat(),
        "candle_time": response["candle_time"],
        "direction": response["direction"],
        "confidence": response["confidence"],
        "raw_prob": response["raw_prob"],
        "signal_active": response["signal_active"],
        "kill_zone": response["kill_zone"],
        "mtf_aligned": response["mtf_aligned"],
        "n_bars_received": len(request.bars),
    }

    try:
        with open(log_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
    except Exception as e:
        logger.error("Failed to log prediction: %s", e)


# =========================================================================
# Endpoints
# =========================================================================

@app.on_event("startup")
async def startup_event():
    """Pre-load model on server startup."""
    try:
        _ensure_predictor()
    except Exception as e:
        logger.error("Failed to load model on startup: %s", e)
        logger.warning("Server running but predictions will fail until model is available.")


@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint."""
    return HealthResponse(
        status="ok",
        model_loaded=_predictor_ready,
        server_time=datetime.utcnow().isoformat(),
    )


@app.post("/predict", response_model=PredictResponse)
async def predict_endpoint(request: PredictRequest):
    """
    Predict the direction of the next 15-minute XAUUSD candle.

    Accepts raw 1-minute OHLCV bars and the target candle open time.
    Internally calculates all features and returns the prediction.
    """
    try:
        _ensure_predictor()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Model not ready: {e}")

    # Parse bars into DataFrame
    try:
        records = [
            {
                "timestamp": pd.Timestamp(bar.timestamp, tz="UTC"),
                "open": bar.open,
                "high": bar.high,
                "low": bar.low,
                "close": bar.close,
                "tick_volume": bar.tick_volume,
            }
            for bar in request.bars
        ]
        df_1m = pd.DataFrame(records)
        df_1m.set_index("timestamp", inplace=True)
        df_1m.sort_index(inplace=True)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid bar data: {e}")

    # Validate minimum bars
    if len(df_1m) < config.MIN_REQUEST_BARS:
        raise HTTPException(
            status_code=400,
            detail=f"Need at least {config.MIN_REQUEST_BARS} bars, got {len(df_1m)}.",
        )

    # Parse current_time
    try:
        current_time = pd.Timestamp(request.current_time, tz="UTC")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid current_time: {e}")

    # Run prediction
    try:
        from predict import predict
        result = predict(df_1m, current_time, timeframe=request.timeframe)
    except Exception as e:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")

    result["server_time"] = datetime.utcnow().isoformat()

    # Log
    _log_prediction(request, result)

    return PredictResponse(**result)


# =========================================================================
# CLI runner
# =========================================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "server:app",
        host=config.SERVER_HOST,
        port=config.SERVER_PORT,
        reload=False,
        log_level="info",
    )
