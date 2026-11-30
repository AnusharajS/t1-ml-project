"""Feature construction for the PEMS04 Random Forest forecasting model."""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_calendar_features(timestamp):
    timestamp = pd.Timestamp(timestamp)
    hour, minute = timestamp.hour, timestamp.minute
    dow, month, day = timestamp.dayofweek, timestamp.month, timestamp.day
    week = int(timestamp.isocalendar().week)
    return {
        "hour": hour,
        "minute": minute,
        "day_of_week": dow,
        "month": month,
        "day_of_month": day,
        "week_of_year": week,
        "is_weekend": int(dow >= 5),
        "hour_sin": np.sin(2 * np.pi * hour / 24),
        "hour_cos": np.cos(2 * np.pi * hour / 24),
        "minute_sin": np.sin(2 * np.pi * minute / 60),
        "minute_cos": np.cos(2 * np.pi * minute / 60),
        "dow_sin": np.sin(2 * np.pi * dow / 7),
        "dow_cos": np.cos(2 * np.pi * dow / 7),
        "month_sin": np.sin(2 * np.pi * month / 12),
        "month_cos": np.cos(2 * np.pi * month / 12),
    }


def build_rf_feature_row(traffic, sensor_id, origin_idx, nearest_neighbors,
                         timestamps, feature_columns,
                         lookback_steps=12, horizon_steps=3):
    """Create a single feature row and its forecast target timestamp.

    traffic shape is [time, sensors, channels], with flow=0,
    occupancy=1, speed=2. origin_idx is the last observed sample.
    """
    sensor_id = int(sensor_id)
    origin_idx = int(origin_idx)
    target_idx = origin_idx + int(horizon_steps)

    if origin_idx < lookback_steps - 1:
        raise ValueError("Not enough historical data for the 60-minute lookback.")
    if target_idx >= traffic.shape[0]:
        raise ValueError("Forecast target is beyond the end of the dataset.")

    start_idx = origin_idx - lookback_steps + 1
    window = traffic[start_idx:origin_idx + 1, sensor_id, :]
    row = {"sensor_id": sensor_id}

    # Lag 12 is oldest; lag 1 is newest.
    for k in range(lookback_steps):
        lag = lookback_steps - k
        row[f"flow_lag_{lag}"] = window[k, 0]
        row[f"occupancy_lag_{lag}"] = window[k, 1]
        row[f"speed_lag_{lag}"] = window[k, 2]

    flows = window[:, 0]
    row["flow_mean_60m"] = np.nanmean(flows)
    row["flow_std_60m"] = np.nanstd(flows)
    row["flow_min_60m"] = np.nanmin(flows)
    row["flow_max_60m"] = np.nanmax(flows)

    for n, neighbor in enumerate(nearest_neighbors[sensor_id]):
        neighbor = int(neighbor)
        for k in range(lookback_steps):
            lag = lookback_steps - k
            row[f"neighbor{n+1}_flow_lag_{lag}"] = (
                traffic[start_idx + k, neighbor, 0] if neighbor >= 0 else np.nan
            )

    row.update(make_calendar_features(timestamps[target_idx]))
    X = pd.DataFrame([row]).reindex(columns=feature_columns)
    return X, timestamps[target_idx]
