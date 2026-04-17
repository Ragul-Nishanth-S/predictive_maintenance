"""
NASA CMAPSS FD001 dataset loader.
Downloads real data if available, otherwise generates realistic synthetic data.
"""

import os
import io
import zipfile
import numpy as np
import pandas as pd
import requests
from sklearn.preprocessing import MinMaxScaler

SEQUENCE_LENGTH = 30
RUL_CLIP = 125
SENSOR_COLUMNS = [f"sensor_{i}" for i in range(1, 22)]
OP_COLUMNS = ["op_setting_1", "op_setting_2", "op_setting_3"]
ALL_FEATURE_COLS = OP_COLUMNS + SENSOR_COLUMNS

NASA_URL = "https://data.nasa.gov/download/ff5v-kuh6/application%2Fzip"


def _download_cmapss() -> pd.DataFrame | None:
    """Attempt to download real CMAPSS FD001 data."""
    try:
        print("  Attempting to download NASA CMAPSS dataset...")
        resp = requests.get(NASA_URL, timeout=15)
        if resp.status_code != 200:
            return None
        z = zipfile.ZipFile(io.BytesIO(resp.content))
        names = z.namelist()
        train_file = next((n for n in names if "train_FD001" in n), None)
        if not train_file:
            return None
        raw = z.read(train_file).decode()
        cols = ["unit_id", "cycle"] + OP_COLUMNS + SENSOR_COLUMNS
        df = pd.read_csv(io.StringIO(raw), sep=r"\s+", header=None, names=cols)
        print("  Real CMAPSS data loaded successfully.")
        return df
    except Exception as e:
        print(f"  Download failed ({e}). Using synthetic data.")
        return None


def _generate_synthetic_cmapss(n_machines: int = 100, seed: int = 42) -> pd.DataFrame:
    """Generate realistic synthetic CMAPSS-like data."""
    rng = np.random.default_rng(seed)
    rows = []

    # Sensor degradation profiles (which sensors degrade meaningfully)
    degrading_sensors = {
        2: (0.3, 0.5),   # temperature proxy
        3: (0.2, 0.4),
        4: (0.25, 0.45),  # vibration proxy
        7: (0.3, 0.6),
        8: (0.1, 0.3),
        11: (0.2, 0.4),
        12: (0.15, 0.35),
        13: (0.1, 0.25),
        15: (0.2, 0.45),
        17: (0.1, 0.3),
        20: (0.1, 0.25),
        21: (0.05, 0.2),
    }

    for unit_id in range(1, n_machines + 1):
        max_cycle = int(rng.integers(150, 380))
        # Baseline sensor values per machine (unit-to-unit variation)
        baselines = rng.uniform(0.2, 0.6, size=21)
        noise_levels = rng.uniform(0.01, 0.04, size=21)
        # Degradation rate per degrading sensor
        deg_rates = {
            s: rng.uniform(lo, hi) / max_cycle
            for s, (lo, hi) in degrading_sensors.items()
        }

        for cycle in range(1, max_cycle + 1):
            progress = cycle / max_cycle  # 0 → 1 as machine ages

            # Operating settings (3 discrete-ish conditions)
            op1 = rng.choice([10.0, 20.0, 25.0]) + rng.normal(0, 0.1)
            op2 = rng.choice([0.0, 0.84, 1.0]) + rng.normal(0, 0.002)
            op3 = rng.choice([60.0, 80.0, 100.0]) + rng.normal(0, 0.5)

            sensors = []
            for s_idx in range(1, 22):
                base = baselines[s_idx - 1]
                noise = rng.normal(0, noise_levels[s_idx - 1])
                if s_idx in deg_rates:
                    # Piecewise: flat early, accelerating degradation near end
                    if progress < 0.6:
                        deg = deg_rates[s_idx] * cycle * 0.3
                    else:
                        deg = deg_rates[s_idx] * cycle * (1 + (progress - 0.6) * 3)
                    val = base + deg + noise
                else:
                    val = base + noise
                sensors.append(float(np.clip(val, 0.0, 1.5)))

            row = [unit_id, cycle, op1, op2, op3] + sensors
            rows.append(row)

    cols = ["unit_id", "cycle"] + OP_COLUMNS + SENSOR_COLUMNS
    df = pd.DataFrame(rows, columns=cols)
    print(f"  Synthetic CMAPSS data generated: {len(df)} rows, {n_machines} machines.")
    return df


def _compute_rul(df: pd.DataFrame) -> pd.DataFrame:
    """Compute RUL and apply piecewise linear clipping at RUL_CLIP."""
    max_cycles = df.groupby("unit_id")["cycle"].max().rename("max_cycle")
    df = df.join(max_cycles, on="unit_id")
    df["rul"] = df["max_cycle"] - df["cycle"]
    df["rul"] = df["rul"].clip(upper=RUL_CLIP)
    df.drop(columns=["max_cycle"], inplace=True)
    return df


def _make_sequences(data: np.ndarray, labels: np.ndarray, seq_len: int):
    """Build overlapping sequences for LSTM input."""
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i : i + seq_len])
        y.append(labels[i + seq_len])
    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)


def load_cmapss_data(
    test_fraction: float = 0.2,
    cache_dir: str = "data/cache",
) -> tuple:
    """
    Main entry point. Returns:
        X_train, y_train, X_test, y_test, scaler, feature_columns, raw_df
    """
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, "cmapss_processed.parquet")

    if os.path.exists(cache_path):
        print("  Loading cached CMAPSS data...")
        df = pd.read_parquet(cache_path)
    else:
        df = _download_cmapss()
        if df is None:
            df = _generate_synthetic_cmapss(n_machines=100)
        df = _compute_rul(df)
        df.to_parquet(cache_path, index=False)

    feature_columns = ALL_FEATURE_COLS

    # Normalize features
    scaler = MinMaxScaler()
    df[feature_columns] = scaler.fit_transform(df[feature_columns])

    # Train/test split by machine ID
    all_units = df["unit_id"].unique()
    rng = np.random.default_rng(0)
    rng.shuffle(all_units)
    split = int(len(all_units) * (1 - test_fraction))
    train_units = set(all_units[:split])
    test_units = set(all_units[split:])

    X_train_list, y_train_list = [], []
    X_test_list, y_test_list = [], []

    for unit_id, group in df.groupby("unit_id"):
        group = group.sort_values("cycle")
        features = group[feature_columns].values
        labels = group["rul"].values
        if len(features) <= SEQUENCE_LENGTH:
            continue
        X_seq, y_seq = _make_sequences(features, labels, SEQUENCE_LENGTH)
        if unit_id in train_units:
            X_train_list.append(X_seq)
            y_train_list.append(y_seq)
        else:
            X_test_list.append(X_seq)
            y_test_list.append(y_seq)

    X_train = np.concatenate(X_train_list, axis=0)
    y_train = np.concatenate(y_train_list, axis=0)
    X_test = np.concatenate(X_test_list, axis=0)
    y_test = np.concatenate(y_test_list, axis=0)

    print(
        f"  Sequences — Train: {X_train.shape}, Test: {X_test.shape}"
    )
    return X_train, y_train, X_test, y_test, scaler, feature_columns, df


if __name__ == "__main__":
    X_tr, y_tr, X_te, y_te, sc, feats, raw = load_cmapss_data()
    print("Train X:", X_tr.shape, "y:", y_tr.shape)
    print("Test  X:", X_te.shape, "y:", y_te.shape)
    print("Features:", feats[:5], "...")
