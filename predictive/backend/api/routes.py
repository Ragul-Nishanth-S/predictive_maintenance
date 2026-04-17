"""
FastAPI router — all prediction and dashboard endpoints.
The router accesses shared state injected via the `app.state` object.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, HTTPException, Request

router = APIRouter()

# Maximum number of prediction history entries kept per machine
MAX_HISTORY = 200


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_state(request: Request):
    """Extract app state (models, streamer, history)."""
    return request.app.state


def _make_prediction(state, machine_id: str) -> dict[str, Any]:
    """
    Run the full prediction pipeline for one machine:
      1. Get next sensor reading from streamer
      2. Get LSTM sequence
      3. RUL model inference
      4. Accumulate sensor history for failure model
      5. Failure model inference
      6. Decision engine
    Returns the combined prediction dict.
    """
    streamer = state.streamer
    rul_model = state.rul_model
    failure_model = state.failure_model
    decision_engine = state.decision_engine
    sensor_history = state.sensor_history  # {machine_id: [sensor_dict, ...]}

    # Step 1: advance streamer
    reading = streamer.get_next_reading(machine_id)
    sensors = reading["sensors"]
    cycle = reading["cycle"]

    # Step 2: build LSTM sequence
    sequence = streamer.get_sequence_for_machine(machine_id, seq_len=30)

    # Step 3: RUL prediction
    rul_result = rul_model.predict(sequence)
    rul = rul_result["rul"]
    confidence = rul_result["confidence"]
    lower_bound = rul_result["lower_bound"]
    upper_bound = rul_result["upper_bound"]

    # Step 4: accumulate sensor history (for failure model context)
    if machine_id not in sensor_history:
        sensor_history[machine_id] = []
    sensor_history[machine_id].append(sensors)
    if len(sensor_history[machine_id]) > 10:
        sensor_history[machine_id].pop(0)

    # Step 5: failure model prediction
    failure_result = failure_model.predict(
        recent_sensor_readings=sensor_history[machine_id],
        current_cycle=cycle,
        rul_estimate=rul,
    )
    failure_prob = failure_result["failure_probability"]
    risk_level = failure_result["risk_level"]

    # Step 6: decision engine
    decision = decision_engine.analyze(
        machine_id=machine_id,
        rul=rul,
        failure_prob=failure_prob,
        sensor_data=sensors,
        confidence=confidence,
    )

    return {
        "machine_id": machine_id,
        "cycle": cycle,
        "rul": rul,
        "rul_lower": lower_bound,
        "rul_upper": upper_bound,
        "confidence": confidence,
        "failure_probability": failure_prob,
        "risk_level": risk_level,
        "status": decision["status"],
        "action": decision["action"],
        "reason": decision["reason"],
        "root_cause": decision.get("root_cause", ""),
        "fix_steps": decision.get("fix_steps", []),
        "urgency_hours": decision["urgency_hours"],
        "recommendations": decision["recommendations"],
        "sensors": sensors,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def _store_prediction(state, machine_id: str, prediction: dict) -> None:
    """Store prediction in in-memory history ring buffer."""
    history: dict[str, list] = state.prediction_history
    if machine_id not in history:
        history[machine_id] = []
    history[machine_id].append(prediction)
    if len(history[machine_id]) > MAX_HISTORY:
        history[machine_id].pop(0)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@router.get("/health")
async def health_check(request: Request):
    """System health check."""
    state = _get_state(request)
    models_loaded = (
        getattr(state, "rul_model", None) is not None
        and getattr(state, "failure_model", None) is not None
        and getattr(state, "streamer", None) is not None
    )
    return {
        "status": "ok",
        "models_loaded": models_loaded,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.get("/machines")
async def list_machines(request: Request):
    """List all machine IDs with lightweight status summary."""
    state = _get_state(request)
    machine_ids = state.streamer.get_machine_ids()
    history: dict[str, list] = state.prediction_history

    results = []
    for mid in machine_ids:
        last = history.get(mid, [{}])[-1]
        results.append(
            {
                "machine_id": mid,
                "status": last.get("status", "UNKNOWN"),
                "last_rul": last.get("rul"),
                "last_failure_probability": last.get("failure_probability"),
                "last_cycle": last.get("cycle"),
                "last_timestamp": last.get("timestamp"),
            }
        )
    return {"machines": results, "count": len(results)}


@router.get("/machines/{machine_id}/predict")
async def predict_machine(machine_id: str, request: Request):
    """
    Advance one cycle for the given machine and return a full prediction.
    """
    state = _get_state(request)

    if machine_id not in state.streamer.get_machine_ids():
        raise HTTPException(status_code=404, detail=f"Machine '{machine_id}' not found.")

    try:
        prediction = _make_prediction(state, machine_id)
        _store_prediction(state, machine_id, prediction)
        return prediction
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/machines/{machine_id}/history")
async def machine_history(machine_id: str, request: Request, limit: int = 50):
    """Return the last *limit* predictions for a machine."""
    state = _get_state(request)

    if machine_id not in state.streamer.get_machine_ids():
        raise HTTPException(status_code=404, detail=f"Machine '{machine_id}' not found.")

    history = state.prediction_history.get(machine_id, [])
    limit = max(1, min(limit, MAX_HISTORY))
    return {
        "machine_id": machine_id,
        "history": history[-limit:],
        "count": len(history[-limit:]),
    }


@router.get("/dashboard/overview")
async def dashboard_overview(request: Request):
    """
    Return the latest prediction for every machine, sorted by urgency:
    CRITICAL → WARNING → HEALTHY.
    """
    state = _get_state(request)
    machine_ids = state.streamer.get_machine_ids()
    history: dict[str, list] = state.prediction_history

    results = []
    for mid in machine_ids:
        entries = history.get(mid, [])
        if entries:
            last = entries[-1]
        else:
            # Return a placeholder for machines with no predictions yet
            last = {
                "machine_id": mid,
                "status": "UNKNOWN",
                "rul": None,
                "failure_probability": None,
                "action": "No data yet — call /machines/{id}/predict first.",
                "urgency_hours": 9999,
                "cycle": 0,
                "timestamp": None,
            }
        results.append(last)

    # Sort: CRITICAL first, WARNING second, HEALTHY last, UNKNOWN at end
    priority = {"CRITICAL": 0, "WARNING": 1, "HEALTHY": 2, "UNKNOWN": 3}
    results.sort(key=lambda r: (priority.get(r.get("status", "UNKNOWN"), 3), r.get("urgency_hours", 9999)))

    return {"machines": results, "count": len(results)}


@router.post("/machines/{machine_id}/reset")
async def reset_machine(machine_id: str, request: Request):
    """Reset the cycle counter for a machine to the beginning."""
    state = _get_state(request)

    if machine_id not in state.streamer.get_machine_ids():
        raise HTTPException(status_code=404, detail=f"Machine '{machine_id}' not found.")

    state.streamer.reset_machine(machine_id)
    # Also clear history for this machine
    state.prediction_history.pop(machine_id, None)
    state.sensor_history.pop(machine_id, None)

    return {
        "machine_id": machine_id,
        "reset": True,
        "message": f"Machine {machine_id} cycle counter reset.",
    }
