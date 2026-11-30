"""PEMS04 Random Forest inference utilities for the Streamlit UI."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from feature_engineering import build_rf_feature_row


PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "data" / "raw" / "pems04.npz"
MODEL_PATH = PROJECT_DIR / "models" / "best_traffic_model.joblib"
METADATA_PATH = PROJECT_DIR / "models" / "model_metadata.json"


def load_rf_assets():
    """Load dataset, trained RF pipeline, metadata, and reconstructed timestamps."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"Metadata not found: {METADATA_PATH}")

    archive = np.load(DATA_PATH)
    traffic = archive["data"]
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)
    model = joblib.load(MODEL_PATH)

    start = pd.Timestamp(metadata["start_timestamp"])
    timestamps = pd.date_range(
        start=start,
        periods=traffic.shape[0],
        freq=f'{metadata["sample_minutes"]}min',
    )

    # Sanity check: saved model and metadata must agree.
    if getattr(model, "n_features_in_", None) != len(metadata["feature_columns"]):
        raise ValueError("Model feature count does not match metadata feature_columns.")

    return traffic, timestamps, model, metadata


def predict_sensor_at_origin(traffic, timestamps, model, metadata, sensor_id, origin_time):
    """Predict one sensor's flow 15 minutes after the selected historical origin.

    The selected origin is snapped to the nearest 5-minute dataset timestamp.
    This is a historical backtest/demo, not a live traffic feed.
    """
    sensor_id = int(sensor_id)
    if not 0 <= sensor_id < int(metadata["num_sensors"]):
        raise ValueError(f"Sensor ID must be between 0 and {metadata['num_sensors'] - 1}.")

    requested = pd.Timestamp(origin_time)
    index = pd.DatetimeIndex(timestamps).get_indexer([requested], method="nearest")[0]
    origin_timestamp = pd.Timestamp(timestamps[index])

    X, target_timestamp = build_rf_feature_row(
        traffic=traffic,
        sensor_id=sensor_id,
        origin_idx=index,
        nearest_neighbors=metadata["nearest_neighbors"],
        timestamps=timestamps,
        feature_columns=metadata["feature_columns"],
        lookback_steps=int(metadata["lookback_steps"]),
        horizon_steps=int(metadata["horizon_steps"]),
    )
    prediction = float(np.asarray(model.predict(X)).reshape(-1)[0])
    actual = float(traffic[index + int(metadata["horizon_steps"]), sensor_id, int(metadata["flow_channel"])])

    return {
        "sensor_id": sensor_id,
        "requested_origin": requested,
        "origin_time": origin_timestamp,
        "target_time": pd.Timestamp(target_timestamp),
        "predicted_flow": prediction,
        "actual_flow": actual,
        "feature_row": X,
    }
