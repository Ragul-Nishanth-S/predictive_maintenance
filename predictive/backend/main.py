"""
Predictive Maintenance Advisor — FastAPI backend entry point.
Initializes all models on startup and serves the prediction API.
"""

from __future__ import annotations

import sys
import os

# Ensure backend/ is on the path when running from project root
sys.path.insert(0, os.path.dirname(__file__))

import uvicorn
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from data.cmapss_loader import load_cmapss_data, SENSOR_COLUMNS
from data.streamer import DataStreamer
from models.rul_model import RULModel
from models.failure_model import FailureModel
from engine.decision_engine import DecisionEngine
from api.routes import router


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: load/train all models. Shutdown: no-op."""
    print("=" * 60)
    print(" Predictive Maintenance Advisor — Starting Up")
    print("=" * 60)

    # ----------------------------------------------------------------
    # 1. Load dataset
    # ----------------------------------------------------------------
    print("\n[1/4] Loading CMAPSS dataset…")
    X_train, y_train, X_test, y_test, scaler, feature_columns, raw_df = load_cmapss_data()
    print(f"      Feature columns: {len(feature_columns)}")

    # ----------------------------------------------------------------
    # 2. RUL model
    # ----------------------------------------------------------------
    print("\n[2/4] Initializing RUL model…")
    rul_model = RULModel(num_features=len(feature_columns))
    rul_model.load_or_train(X_train, y_train)

    # ----------------------------------------------------------------
    # 3. Failure model
    # ----------------------------------------------------------------
    print("\n[3/4] Initializing failure probability model…")
    failure_model = FailureModel()
    failure_model.load_or_train(df=raw_df, sensor_columns=SENSOR_COLUMNS)

    # ----------------------------------------------------------------
    # 4. Streamer + Decision Engine
    # ----------------------------------------------------------------
    print("\n[4/4] Initializing DataStreamer and DecisionEngine…")
    streamer = DataStreamer()
    decision_engine = DecisionEngine()

    # Attach shared state to app
    app.state.rul_model = rul_model
    app.state.failure_model = failure_model
    app.state.streamer = streamer
    app.state.decision_engine = decision_engine
    app.state.prediction_history: dict = {}   # {machine_id: [prediction_dict, ...]}
    app.state.sensor_history: dict = {}        # {machine_id: [sensor_dict, ...]}

    print("\n" + "=" * 60)
    print(" System ready. Listening on http://localhost:8000")
    print(" Docs: http://localhost:8000/docs")
    print("=" * 60 + "\n")

    yield  # Application runs here

    print("\nShutting down Predictive Maintenance Advisor.")


# ----------------------------------------------------------------
# App factory
# ----------------------------------------------------------------

app = FastAPI(
    title="Predictive Maintenance Advisor",
    description=(
        "Real-time industrial equipment health monitoring powered by "
        "LSTM-based RUL prediction and GradientBoosting failure classification."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow all origins so the Streamlit frontend can connect freely
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register all routes under /api/v1
app.include_router(router, prefix="/api/v1", tags=["Predictions"])

# Also expose routes at root for convenience
app.include_router(router, tags=["Root"])


@app.get("/")
async def root():
    return {
        "service": "Predictive Maintenance Advisor",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/health",
    }


if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
    )
