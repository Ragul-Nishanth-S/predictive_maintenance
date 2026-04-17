"""
RUL (Remaining Useful Life) prediction model.
LSTM architecture with Monte Carlo Dropout for uncertainty quantification.
Compatible with TensorFlow 2.20+ / Keras 3.x and Python 3.13.
"""

from __future__ import annotations

import os
import numpy as np

# Suppress TF info/warning logs before import
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import tensorflow as tf
import keras
from keras import layers

SAVE_DIR = os.path.join(os.path.dirname(__file__), "saved")
MODEL_PATH = os.path.join(SAVE_DIR, "rul_model.keras")
MC_PASSES = 10  # Monte Carlo forward passes for uncertainty estimation


class RULModel:
    """LSTM-based Remaining Useful Life predictor."""

    def __init__(self, num_features: int = 24, seq_len: int = 30) -> None:
        self.num_features = num_features
        self.seq_len = seq_len
        self.model: keras.Model | None = None
        os.makedirs(SAVE_DIR, exist_ok=True)

    # ------------------------------------------------------------------
    # Architecture
    # ------------------------------------------------------------------

    def build_model(self) -> keras.Model:
        """Build and compile the LSTM model."""
        inputs = keras.Input(shape=(self.seq_len, self.num_features), name="sensor_sequence")

        x = layers.LSTM(128, return_sequences=True, name="lstm_1")(inputs)
        x = layers.Dropout(0.2, name="drop_1")(x)
        x = layers.LSTM(64, return_sequences=False, name="lstm_2")(x)
        x = layers.Dropout(0.2, name="drop_2")(x)
        x = layers.Dense(32, activation="relu", name="dense_1")(x)
        outputs = layers.Dense(1, activation="linear", name="rul_output")(x)

        model = keras.Model(inputs, outputs, name="RUL_LSTM")
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss="mse",
            metrics=["mae"],
        )
        self.model = model
        return model

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        epochs: int = 50,
        batch_size: int = 256,
    ) -> keras.callbacks.History:
        """Train the model and save weights."""
        if self.model is None:
            self.build_model()

        print(f"  Training RUL LSTM — {X_train.shape[0]} samples, up to {epochs} epochs…")

        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=5,
                restore_best_weights=True,
                verbose=1,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss", factor=0.5, patience=3, min_lr=1e-5, verbose=0
            ),
        ]

        history = self.model.fit(
            X_train,
            y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.1,
            callbacks=callbacks,
            verbose=1,
        )

        self.model.save(MODEL_PATH)
        print(f"  RUL model saved to {MODEL_PATH}")
        return history

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def predict(self, sequence: np.ndarray) -> dict:
        """
        Predict RUL with uncertainty via Monte Carlo Dropout.

        Args:
            sequence: ndarray of shape (1, seq_len, num_features)

        Returns:
            {rul, confidence, lower_bound, upper_bound}
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_or_train() first.")

        # Ensure correct shape
        if sequence.ndim == 2:
            sequence = sequence[np.newaxis, :, :]

        # Convert to tensor
        seq_tensor = tf.constant(sequence, dtype=tf.float32)

        # Monte Carlo forward passes (Dropout active during inference)
        mc_predictions = []
        for _ in range(MC_PASSES):
            pred = self.model(seq_tensor, training=True)  # training=True keeps Dropout on
            mc_predictions.append(float(pred.numpy().squeeze()))

        mc_array = np.array(mc_predictions)
        mean_rul = float(np.mean(mc_array))
        std_rul = float(np.std(mc_array))

        # Clamp RUL to reasonable range
        mean_rul = max(0.0, min(mean_rul, 200.0))

        # Confidence: high when std is small relative to mean
        if mean_rul > 1e-6:
            raw_conf = 1.0 - (std_rul / (mean_rul + 1e-8))
        else:
            raw_conf = 0.0
        confidence = float(np.clip(raw_conf, 0.0, 1.0))

        lower = max(0.0, mean_rul - 1.96 * std_rul)
        upper = mean_rul + 1.96 * std_rul

        return {
            "rul": round(mean_rul, 2),
            "confidence": round(confidence, 4),
            "lower_bound": round(lower, 2),
            "upper_bound": round(upper, 2),
        }

    # ------------------------------------------------------------------
    # Load or train
    # ------------------------------------------------------------------

    def load_or_train(
        self,
        X_train: np.ndarray | None = None,
        y_train: np.ndarray | None = None,
    ) -> None:
        """Load saved model if it exists, otherwise train from scratch."""
        if os.path.exists(MODEL_PATH):
            print(f"  Loading saved RUL model from {MODEL_PATH}…")
            self.model = keras.models.load_model(MODEL_PATH)
            print("  RUL model loaded.")
        else:
            if X_train is None or y_train is None:
                raise ValueError("No saved model found and no training data provided.")
            self.build_model()
            self.train(X_train, y_train)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from data.cmapss_loader import load_cmapss_data

    X_tr, y_tr, X_te, y_te, scaler, feats, _ = load_cmapss_data()
    model = RULModel(num_features=X_tr.shape[2])
    model.load_or_train(X_tr, y_tr)
    result = model.predict(X_te[:1])
    print("Prediction:", result)
    print("Actual RUL:", y_te[0])
