import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta

from rf_predictor import load_rf_assets, predict_sensor_at_origin

st.set_page_config(
    page_title="Traffic Forecasting Dashboard",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------- Theme / presentation ----------
st.markdown("""
<style>
    .block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
    div[data-testid="stMetric"] {
        background: rgba(120, 120, 120, 0.08);
        border: 1px solid rgba(120, 120, 120, 0.16);
        padding: 14px 16px;
        border-radius: 14px;
    }
    .hero {
        padding: 1.25rem 1.5rem;
        border-radius: 18px;
        background: linear-gradient(120deg, #0b3d3a, #167c68);
        color: white;
        margin-bottom: 1rem;
    }
    .hero h1 {margin: 0; color: white;}
    .hero p {margin: .4rem 0 0 0; opacity: .9;}
    .small-note {color: #777; font-size: .88rem;}
</style>
""", unsafe_allow_html=True)

# ---------- Load actual dataset and trained model ----------
@st.cache_resource
def get_assets():
    return load_rf_assets()

try:
    traffic, timestamps, rf_model, metadata = get_assets()
    assets_loaded = True
except Exception as e:
    assets_loaded = False
    st.error(f"Could not load the PEMS04 data/model files: {e}")

# ---------- Sidebar ----------
st.sidebar.title("🚦 Traffic Lab")
st.sidebar.caption("PEMS04 · Traffic-flow forecasting")
page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Traffic Prediction", "Sensor Explorer", "Model Comparison"],
)
st.sidebar.divider()
if assets_loaded:
    st.sidebar.success("Real dataset + Random Forest loaded")
    st.sidebar.caption("Historical dataset forecasting · not a live traffic feed")
else:
    st.sidebar.error("Dataset/model assets could not be loaded")

# ---------- Chart helper ----------
def history_chart(df, predicted=None, prediction_time=None, actual_at_target=None, title="Traffic flow"):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["time"], y=df["flow"], mode="lines+markers",
        name="Historical flow", line=dict(width=3)
    ))
    if predicted is not None and prediction_time is not None:
        fig.add_trace(go.Scatter(
            x=[prediction_time], y=[predicted], mode="markers",
            name="RF forecast (+15 min)", marker=dict(size=13, symbol="diamond")
        ))
        fig.add_trace(go.Scatter(
            x=[df["time"].iloc[-1], prediction_time],
            y=[df["flow"].iloc[-1], predicted], mode="lines",
            name="Forecast segment", line=dict(dash="dash", width=2)
        ))
    if actual_at_target is not None and prediction_time is not None:
        fig.add_trace(go.Scatter(
            x=[prediction_time], y=[actual_at_target], mode="markers",
            name="Actual at target", marker=dict(size=12, symbol="x")
        ))
    fig.update_layout(
        title=title, xaxis_title="Time", yaxis_title="Traffic flow",
        template="plotly_white", height=390, margin=dict(l=10, r=10, t=45, b=10),
        legend=dict(orientation="h", y=1.12, x=0)
    )
    return fig

def get_sensor_history(sensor_id, start_idx, end_idx):
    """Return actual flow measurements for one sensor and index range."""
    start_idx = max(0, int(start_idx))
    end_idx = min(len(timestamps), int(end_idx))
    return pd.DataFrame({
        "time": timestamps[start_idx:end_idx],
        "flow": traffic[start_idx:end_idx, sensor_id, 0],
        "occupancy": traffic[start_idx:end_idx, sensor_id, 1],
        "speed": traffic[start_idx:end_idx, sensor_id, 2],
    })

def nearest_timestamp_index(requested_time):
    return pd.DatetimeIndex(timestamps).get_indexer(
        [pd.Timestamp(requested_time)], method="nearest"
    )[0]

# ---------- Overview ----------
if page == "Overview":
    st.markdown("""
    <div class="hero">
      <h1>Traffic Forecasting Dashboard</h1>
      <p>Explore traffic patterns and generate short-term traffic-flow forecasts from the PEMS04 dataset.</p>
    </div>
    """, unsafe_allow_html=True)

    if assets_loaded:
        st.caption("Connected to the real PEMS04 dataset and trained Random Forest model.")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Sensors", traffic.shape[1])
        c2.metric("Sampling interval", f'{metadata["sample_minutes"]} min')
        c3.metric("Lookback window", f'{metadata["lookback_steps"] * metadata["sample_minutes"]} min')
        c4.metric("Forecast horizon", f'{metadata["horizon_steps"] * metadata["sample_minutes"]} min')

        st.subheader("Project workflow")
        st.markdown("""
        **Historical traffic data → Feature construction → Trained Random Forest → 15-minute forecast**

        The dashboard currently runs real inference using the trained Random Forest model.
        STGCN integration is a future step.
        """)

        left, right = st.columns([1.25, 1])
        with left:
            st.subheader("Actual traffic pattern")
            sensor_preview = st.selectbox("Preview sensor", list(range(traffic.shape[1])), index=46, key="overview_sensor")
            preview_start = max(0, len(timestamps) - 288)  # last day of data
            preview_df = get_sensor_history(sensor_preview, preview_start, len(timestamps))
            st.plotly_chart(history_chart(preview_df, title=f"Sensor {sensor_preview} — actual PEMS04 flow"), use_container_width=True)
        with right:
            st.subheader("Model")
            st.markdown("""
            - **Random Forest** — trained classical ML model
            - **STGCN** — spatial-temporal graph model (not yet connected to this UI)
            """)
            st.info("Predictions are historical backtests using the PEMS04 dataset—not live traffic.")

    else:
        st.warning("Please ensure the data and model files are present in the project folders.")

# ---------- Prediction ----------
elif page == "Traffic Prediction":
    st.title("🔮 Traffic Prediction")
    st.write("Choose a sensor and a historical forecast origin. The trained Random Forest predicts flow 15 minutes ahead.")

    if not assets_loaded:
        st.stop()

    min_time = pd.Timestamp(timestamps[12]).to_pydatetime()
    max_time = pd.Timestamp(timestamps[-4]).to_pydatetime()

    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            sensor = st.selectbox("Sensor ID", list(range(traffic.shape[1])), index=46)
        with col2:
            model_name = st.selectbox("Model", ["Random Forest"])
        with col3:
            forecast_origin = st.datetime_input(
                "Forecast origin",
                value=datetime(2018, 1, 20, 10, 0),
                min_value=min_time,
                max_value=max_time,
                step=timedelta(minutes=5),
            )
        submitted = st.form_submit_button("Generate prediction", type="primary", use_container_width=True)

    if submitted:
        try:
            result = predict_sensor_at_origin(
                traffic, timestamps, rf_model, metadata,
                sensor_id=int(sensor), origin_time=forecast_origin
            )
            origin_idx = nearest_timestamp_index(result["origin_time"])
            target_idx = origin_idx + int(metadata["horizon_steps"])
            target_time = result["target_time"]

            # Show the 12 historical observations used by the model (60 minutes).
            history_start = origin_idx - int(metadata["lookback_steps"]) + 1
            history_df = get_sensor_history(sensor, history_start, origin_idx + 1)
            predicted = result["predicted_flow"]
            actual = result["actual_flow"]

            st.subheader("Forecast result — REAL MODEL")
            a, b, c, d = st.columns(4)
            a.metric("Predicted flow", f"{predicted:.2f}")
            b.metric("Actual flow (+15 min)", f"{actual:.2f}")
            c.metric("Absolute error", f"{abs(predicted - actual):.2f}")
            d.metric("Sensor", str(sensor))

            st.markdown(f"""
            **Forecast origin:** {result["origin_time"]}  
            **Target time:** {target_time}  
            **Model:** Random Forest
            """)

            st.plotly_chart(
                history_chart(
                    history_df, predicted, target_time, actual_at_target=actual,
                    title=f"Sensor {sensor} — 60-minute history and 15-minute forecast"
                ),
                use_container_width=True
            )

            with st.expander("Inspect the 60-minute input history"):
                st.dataframe(history_df, hide_index=True, use_container_width=True)

            st.success("This prediction was generated by the trained Random Forest model using the actual PEMS04 data.")
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.exception(e)

# ---------- Sensor Explorer ----------
elif page == "Sensor Explorer":
    st.title("🛰️ Sensor Explorer")
    if not assets_loaded:
        st.stop()

    sensor = st.selectbox("Choose sensor", list(range(traffic.shape[1])), index=46)
    st.write(f"Exploring **Sensor {sensor}**")

    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("Start date", value=pd.Timestamp(timestamps[0]).date(),
                                   min_value=pd.Timestamp(timestamps[0]).date(),
                                   max_value=pd.Timestamp(timestamps[-1]).date())
    with col2:
        end_date = st.date_input("End date", value=pd.Timestamp(timestamps[min(287, len(timestamps)-1)]).date(),
                                 min_value=pd.Timestamp(timestamps[0]).date(),
                                 max_value=pd.Timestamp(timestamps[-1]).date())

    if start_date > end_date:
        st.error("Start date must be before or equal to end date.")
        st.stop()

    start_idx = pd.DatetimeIndex(timestamps).searchsorted(pd.Timestamp(start_date))
    end_idx = pd.DatetimeIndex(timestamps).searchsorted(pd.Timestamp(end_date) + pd.Timedelta(days=1))
    df = get_sensor_history(sensor, start_idx, end_idx)

    st.subheader(f"Sensor {sensor} — real traffic measurements")
    st.plotly_chart(history_chart(df, title=f"Sensor {sensor} — PEMS04 traffic flow"), use_container_width=True)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Mean flow", f"{df.flow.mean():.2f}" if len(df) else "N/A")
    col2.metric("Maximum flow", f"{df.flow.max():.2f}" if len(df) else "N/A")
    col3.metric("Mean occupancy", f"{df.occupancy.mean():.4f}" if len(df) else "N/A")
    col4.metric("Mean speed", f"{df.speed.mean():.2f}" if len(df) else "N/A")

    with st.expander("View raw measurements for this selection"):
        st.dataframe(df, hide_index=True, use_container_width=True)

# ---------- Model comparison ----------
elif page == "Model Comparison":
    st.title("📊 Model Comparison")
    st.write("Initial evaluation results from the team's model experiments.")

    results = pd.DataFrame({
        "Model": ["Random Forest", "STGCN"],
        "Test MAE": [20.489, 22.475],
        "Test RMSE": [31.954, 33.898],
    })
    st.caption("Confirm these numbers against the final notebook before using them in the final presentation.")
    st.dataframe(results, hide_index=True, use_container_width=True)

    fig = go.Figure()
    fig.add_trace(go.Bar(x=results["Model"], y=results["Test MAE"], name="MAE"))
    fig.add_trace(go.Bar(x=results["Model"], y=results["Test RMSE"], name="RMSE"))
    fig.update_layout(barmode="group", template="plotly_white", height=400, yaxis_title="Error")
    st.plotly_chart(fig, use_container_width=True)

    st.info("Next additions could include more models, peak/off-peak comparisons, weekday/weekend analysis, and sensor-level errors after the final result tables are confirmed.")
