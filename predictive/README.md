# 🏭 Predictive Maintenance Advisor

A production-grade, real-time predictive maintenance system for industrial equipment powered by LSTM-based Remaining Useful Life (RUL) prediction and Gradient Boosting failure classification — trained on the NASA CMAPSS dataset.

---

## System Architecture

```
┌───────────────────────────────────────────────────────────────┐
│                     Streamlit Dashboard                       │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐    │
│  │ Fleet Table  │  │ Machine Detail│  │ Live Alert Feed  │    │
│  └──────────────┘  └──────────────┘  └──────────────────┘    │
│         ↕ HTTP REST (JSON)                                    │
├───────────────────────────────────────────────────────────────┤
│                   FastAPI Backend (port 8000)                  │
│  ┌────────────┐  ┌─────────────┐  ┌──────────────────────┐   │
│  │ DataStreamer│  │  RUL Model  │  │   Failure Model      │   │
│  │ (CMAPSS)   │  │  (LSTM)     │  │ (GradientBoosting)   │   │
│  └────────────┘  └─────────────┘  └──────────────────────┘   │
│              ↕              ↓                                 │
│         ┌─────────────────────────────┐                       │
│         │     Decision Engine         │                       │
│         │   (Rule-based, 7 rules)     │                       │
│         └─────────────────────────────┘                       │
└───────────────────────────────────────────────────────────────┘
```

---

## Setup Instructions

### Prerequisites
- Python 3.10+
- pip (or conda)

### 1 — Install backend dependencies

```bash
cd backend
pip install -r requirements.txt
```

### 2 — Install frontend dependencies

```bash
cd frontend
pip install -r requirements.txt
```

---

## Running the System

### Start the Backend

```bash
cd backend
uvicorn main:app --reload --port 8000
```

On first run the system will:
1. Generate synthetic NASA CMAPSS FD001-style data (100 machines, ~150–380 cycles each)
2. Train the LSTM RUL model (early-stopped, ~5–15 epochs in practice)
3. Train the GradientBoosting failure classifier
4. Cache all data and models to disk for fast subsequent starts

Expected output:
```
============================================================
 Predictive Maintenance Advisor — Starting Up
============================================================
[1/4] Loading CMAPSS dataset...
  Synthetic CMAPSS data generated: 26 350 rows, 100 machines.
[2/4] Initializing RUL model...
  Training RUL LSTM — 64 000 samples, up to 50 epochs...
[3/4] Initializing failure probability model...
[4/4] Initializing DataStreamer and DecisionEngine...
 System ready. Listening on http://localhost:8000
```

### Start the Frontend

In a **separate terminal**:

```bash
cd frontend
streamlit run app.py
```

The dashboard will open at **http://localhost:8501**.

---

## API Endpoint Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | System health check |
| `GET` | `/machines` | List all machines with latest status |
| `GET` | `/machines/{id}/predict` | Advance one cycle and return prediction |
| `GET` | `/machines/{id}/history?limit=50` | Last N predictions for a machine |
| `GET` | `/dashboard/overview` | All machines sorted by urgency |
| `POST` | `/machines/{id}/reset` | Reset cycle counter for a machine |

All endpoints are also mirrored under `/api/v1/`.

Interactive docs: **http://localhost:8000/docs**

---

## Prediction Response Schema

```json
{
  "machine_id": "M001",
  "cycle": 42,
  "rul": 83.5,
  "rul_lower": 79.2,
  "rul_upper": 87.8,
  "confidence": 0.921,
  "failure_probability": 0.14,
  "risk_level": "low",
  "status": "HEALTHY",
  "action": "Machine operating within normal parameters. Next scheduled check in 30 cycles.",
  "reason": "All sensor readings within normal operating ranges.",
  "urgency_hours": 720,
  "recommendations": ["Continue standard preventive maintenance schedule.", "..."],
  "sensors": {"sensor_1": 0.42, "sensor_2": 0.31, "...": "..."},
  "timestamp": "2025-01-01T00:00:00+00:00"
}
```

---

## Decision Engine Rules

| Priority | Condition | Status | Urgency |
|----------|-----------|--------|---------|
| 1 | RUL ≤ 10 AND failure_prob > 0.70 | 🔴 CRITICAL | 1 hour |
| 2 | RUL ≤ 25 AND failure_prob > 0.50 | 🔴 CRITICAL | 4 hours |
| 3 | Vibration (sensor_4) > 0.80 | 🟡 WARNING | 12 hours |
| 4 | Temperature (sensor_2) > 0.85 | 🟡 WARNING | 12 hours |
| 5 | RUL ≤ 50 AND failure_prob > 0.30 | 🟡 WARNING | 48 hours |
| 6 | RUL > 100 AND failure_prob < 0.20 | 🟢 HEALTHY | 720 hours |
| 7 | Default catch-all | 🟡 WARNING | 24 hours |

---

## Models

### RUL LSTM Model
- Architecture: LSTM(128) → Dropout(0.2) → LSTM(64) → Dropout(0.2) → Dense(32) → Dense(1)
- Uncertainty: Monte Carlo Dropout (10 forward passes)
- Saved: `backend/models/saved/rul_model.keras`

### Failure Probability Model
- Algorithm: GradientBoostingClassifier (200 trees, depth 4)
- Features: mean/std/slope of last 5 sensor readings per sensor, normalised cycle, RUL estimate
- Label: failure within 30 cycles (binary)
- Saved: `backend/models/saved/failure_model.pkl`

---

## Dataset

Data source: NASA Turbofan Engine Degradation Simulation (CMAPSS FD001).  
If the download fails, realistic synthetic data is generated automatically with matching schema (100 machines, degradation patterns, operating settings).

---

## Expected Dashboard

- **Fleet Overview table**: 100 machines colour-coded (red/yellow/green)
- **Machine Detail panel**: RUL trend line with confidence band, failure probability gauge, top-5 sensor bar chart
- **Live Alert Feed**: colour-coded log of recent CRITICAL/WARNING events
- **Auto-refresh**: configurable 3–10 second loop
