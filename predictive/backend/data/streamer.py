"""
DataStreamer: simulates real-time sensor readings by replaying CMAPSS data
one cycle at a time per machine, tracking position in a per-machine cursor.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from data.cmapss_loader import (
    ALL_FEATURE_COLS,
    SENSOR_COLUMNS,
    OP_COLUMNS,
    load_cmapss_data,
)


class DataStreamer:
    """
    Streams sensor readings one cycle at a time per machine.
    Wraps back to cycle 1 when the machine's history is exhausted.
    """

    def __init__(self) -> None:
        print("  Initializing DataStreamer…")
        (
            _X_train,
            _y_train,
            _X_test,
            _y_test,
            self.scaler,
            self.feature_columns,
            self.raw_df,
        ) = load_cmapss_data()

        # Build per-machine lookup: {unit_id: sorted DataFrame}
        self._machines: dict[str, pd.DataFrame] = {}
        self._cursors: dict[str, int] = {}   # current index into the sorted frame
        self._latest: dict[str, dict] = {}   # last returned reading

        for unit_id, group in self.raw_df.groupby("unit_id"):
            machine_key = f"M{int(unit_id):03d}"
            sorted_group = group.sort_values("cycle").reset_index(drop=True)
            self._machines[machine_key] = sorted_group
            self._cursors[machine_key] = 0

        self.machine_ids: list[str] = sorted(self._machines.keys())
        print(f"  DataStreamer ready: {len(self.machine_ids)} machines.")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get_next_reading(self, machine_id: str) -> dict[str, Any]:
        """
        Return the next sensor reading row for *machine_id*.
        Resets to cycle 0 when the machine's data is exhausted.
        """
        if machine_id not in self._machines:
            raise ValueError(f"Unknown machine: {machine_id!r}")

        frame = self._machines[machine_id]
        idx = self._cursors[machine_id]

        # Wrap around
        if idx >= len(frame):
            idx = 0
            self._cursors[machine_id] = 0

        row = frame.iloc[idx]
        self._cursors[machine_id] = idx + 1

        sensors: dict[str, float] = {}
        for col in SENSOR_COLUMNS:
            val = row.get(col, 0.0)
            sensors[col] = float(val) if not (isinstance(val, float) and np.isnan(val)) else 0.0

        op_settings: dict[str, float] = {}
        for col in OP_COLUMNS:
            val = row.get(col, 0.0)
            op_settings[col] = float(val) if not (isinstance(val, float) and np.isnan(val)) else 0.0

        reading = {
            "machine_id": machine_id,
            "cycle": int(row["cycle"]),
            "sensors": sensors,
            "op_settings": op_settings,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "max_cycle": int(frame["cycle"].max()),
        }
        self._latest[machine_id] = reading
        return reading

    def get_sequence_for_machine(self, machine_id: str, seq_len: int = 30) -> np.ndarray | None:
        """
        Return the last *seq_len* cycles of normalised feature data as an
        ndarray of shape (1, seq_len, n_features) suitable for LSTM inference.
        Returns None if fewer than seq_len cycles have been seen.
        """
        if machine_id not in self._machines:
            return None

        frame = self._machines[machine_id]
        cursor = self._cursors[machine_id]
        # cursor points to the *next* unread row, so seen rows are [0, cursor)
        seen_end = cursor  # exclusive
        seen_start = max(0, seen_end - seq_len)
        slice_ = frame.iloc[seen_start:seen_end]

        if len(slice_) < seq_len:
            # Pad with first row if not enough history yet
            pad_rows = seq_len - len(slice_)
            pad_frame = pd.concat(
                [frame.iloc[[0]] for _ in range(pad_rows)] + [slice_],
                ignore_index=True,
            )
            slice_ = pad_frame

        features = slice_[self.feature_columns].values.astype(np.float32)
        # Replace NaN
        features = np.nan_to_num(features, nan=0.0)
        return features[np.newaxis, :, :]  # (1, seq_len, n_features)

    def get_all_machine_status(self) -> list[dict[str, Any]]:
        """Return a lightweight summary dict for every machine."""
        summaries = []
        for mid in self.machine_ids:
            last = self._latest.get(mid)
            cursor = self._cursors[mid]
            max_cycle = int(self._machines[mid]["cycle"].max())
            summaries.append(
                {
                    "machine_id": mid,
                    "cycles_streamed": cursor,
                    "max_cycle": max_cycle,
                    "last_timestamp": last["timestamp"] if last else None,
                    "last_cycle": last["cycle"] if last else None,
                }
            )
        return summaries

    def reset_machine(self, machine_id: str) -> None:
        """Reset the cycle counter for a machine to the beginning."""
        if machine_id not in self._machines:
            raise ValueError(f"Unknown machine: {machine_id!r}")
        self._cursors[machine_id] = 0
        self._latest.pop(machine_id, None)

    def get_machine_ids(self) -> list[str]:
        return self.machine_ids


if __name__ == "__main__":
    streamer = DataStreamer()
    for _ in range(3):
        reading = streamer.get_next_reading("M001")
        print(f"Cycle {reading['cycle']}: sensors={list(reading['sensors'].values())[:3]}")
    seq = streamer.get_sequence_for_machine("M001")
    print("Sequence shape:", seq.shape if seq is not None else None)
