"""
FailureModel: GradientBoostingClassifier that estimates probability of
failure within the next 30 cycles based on recent sensor trends.
"""

from __future__ import annotations

import os
import pickle

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler as SkScaler

SAVE_DIR = os.path.join(os.path.dirname(__file__), "saved")
MODEL_PATH = os.path.join(SAVE_DIR, "failure_model.pkl")
FAILURE_HORIZON = 30  # label = 1 if true RUL <= 30


def _build_features(
    df: pd.DataFrame,
    sensor_columns: list[str],
    window: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    For each row (after the first *window* cycles), compute:
      - mean/std/linear-trend of each sensor over last *window* cycles
      - current cycle (normalised by max cycle)
      - RUL estimate (passed-through from the df)
    Returns X (features), y (binary label).
    """
    records = []
    labels = []

    for _unit_id, group in df.groupby("unit_id"):
        group = group.sort_values("cycle").reset_index(drop=True)
        max_cycle = group["cycle"].max()
        sensor_vals = group[sensor_columns].values.astype(np.float32)
        ruls = group["rul"].values

        for i in range(window, len(group)):
            window_data = sensor_vals[i - window : i]
            feat_row = []

            # Per-sensor: mean, std, linear trend (slope)
            for s in range(window_data.shape[1]):
                col = window_data[:, s]
                feat_row.append(float(np.mean(col)))
                feat_row.append(float(np.std(col) + 1e-8))
                # Linear trend via least-squares slope
                x_idx = np.arange(len(col), dtype=np.float32)
                slope = float(np.polyfit(x_idx, col, 1)[0])
                feat_row.append(slope)

            # Normalised current cycle
            feat_row.append(float(group["cycle"].iloc[i]) / float(max_cycle + 1e-8))
            # RUL estimate (normalised to [0,1] by clipping at 125)
            feat_row.append(float(ruls[i]) / 125.0)

            records.append(feat_row)
            labels.append(1 if ruls[i] <= FAILURE_HORIZON else 0)

    X = np.array(records, dtype=np.float32)
    y = np.array(labels, dtype=np.int32)
    return X, y


class FailureModel:
    """Binary failure-risk classifier using GradientBoosting."""

    def __init__(self) -> None:
        self.clf: GradientBoostingClassifier | None = None
        self.feat_scaler: SkScaler | None = None
        self.sensor_columns: list[str] = []
        os.makedirs(SAVE_DIR, exist_ok=True)

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(
        self,
        df: pd.DataFrame,
        sensor_columns: list[str],
        window: int = 5,
    ) -> None:
        """Fit the classifier on the full dataset DataFrame."""
        self.sensor_columns = sensor_columns
        print("  Building failure-model features…")
        X, y = _build_features(df, sensor_columns, window)
        print(f"  Failure dataset: {X.shape[0]} samples, positive rate: {y.mean():.2%}")

        self.feat_scaler = SkScaler()
        X_scaled = self.feat_scaler.fit_transform(X)

        self.clf = GradientBoostingClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            random_state=42,
            verbose=0,
        )
        print("  Training GradientBoostingClassifier…")
        self.clf.fit(X_scaled, y)
        print("  Failure model trained.")

        # Save
        bundle = {
            "clf": self.clf,
            "feat_scaler": self.feat_scaler,
            "sensor_columns": self.sensor_columns,
        }
        with open(MODEL_PATH, "wb") as f:
            pickle.dump(bundle, f)
        print(f"  Failure model saved to {MODEL_PATH}")

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, recent_sensor_readings: list[dict], current_cycle: int, rul_estimate: float) -> dict:
        """
        Predict failure probability from the last N sensor readings.

        Args:
            recent_sensor_readings: list of dicts with sensor_name→float, ordered oldest→newest
            current_cycle: current machine cycle number
            rul_estimate: RUL from the LSTM model

        Returns:
            {failure_probability: float, risk_level: str}
        """
        if self.clf is None or self.feat_scaler is None:
            raise RuntimeError("Failure model not loaded.")

        window = 5
        # If fewer readings than window, pad with the first entry
        if len(recent_sensor_readings) < window:
            pad = [recent_sensor_readings[0]] * (window - len(recent_sensor_readings))
            readings = pad + recent_sensor_readings
        else:
            readings = recent_sensor_readings[-window:]

        feat_row = []
        for sensor in self.sensor_columns:
            vals = [r.get(sensor, 0.0) for r in readings]
            arr = np.array(vals, dtype=np.float32)
            feat_row.append(float(np.mean(arr)))
            feat_row.append(float(np.std(arr) + 1e-8))
            x_idx = np.arange(len(arr), dtype=np.float32)
            slope = float(np.polyfit(x_idx, arr, 1)[0])
            feat_row.append(slope)

        # Normalised cycle and RUL (use a safe max_cycle proxy of 350)
        feat_row.append(float(current_cycle) / 350.0)
        feat_row.append(float(max(0.0, rul_estimate)) / 125.0)

        X = np.array(feat_row, dtype=np.float32).reshape(1, -1)

        # Handle feature dimension mismatch (pad or trim)
        expected_dim = self.feat_scaler.n_features_in_
        actual_dim = X.shape[1]
        if actual_dim < expected_dim:
            X = np.pad(X, ((0, 0), (0, expected_dim - actual_dim)))
        elif actual_dim > expected_dim:
            X = X[:, :expected_dim]

        X_scaled = self.feat_scaler.transform(X)
        prob = float(self.clf.predict_proba(X_scaled)[0, 1])
        prob = float(np.clip(prob, 0.0, 1.0))

        if prob < 0.3:
            risk_level = "low"
        elif prob <= 0.7:
            risk_level = "medium"
        else:
            risk_level = "high"

        return {
            "failure_probability": round(prob, 4),
            "risk_level": risk_level,
        }

    # ------------------------------------------------------------------
    # Load or train
    # ------------------------------------------------------------------

    def load_or_train(
        self,
        df: pd.DataFrame | None = None,
        sensor_columns: list[str] | None = None,
    ) -> None:
        """Load saved model if available, else train from scratch."""
        if os.path.exists(MODEL_PATH):
            print(f"  Loading saved failure model from {MODEL_PATH}…")
            with open(MODEL_PATH, "rb") as f:
                bundle = pickle.load(f)
            self.clf = bundle["clf"]
            self.feat_scaler = bundle["feat_scaler"]
            self.sensor_columns = bundle["sensor_columns"]
            print("  Failure model loaded.")
        else:
            if df is None or sensor_columns is None:
                raise ValueError("No saved model found and no training data provided.")
            self.train(df, sensor_columns)


if __name__ == "__main__":
    from data.cmapss_loader import SENSOR_COLUMNS, load_cmapss_data

    _, _, _, _, _, _, raw_df = load_cmapss_data()
    fm = FailureModel()
    fm.load_or_train(raw_df, SENSOR_COLUMNS)
    sample_readings = [{s: 0.5 for s in SENSOR_COLUMNS}] * 5
    result = fm.predict(sample_readings, current_cycle=100, rul_estimate=40.0)
    print("Failure prediction:", result)
