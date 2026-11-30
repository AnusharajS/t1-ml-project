import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta
from pathlib import Path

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
</style>
""", unsafe_allow_html=True)

# ---------- Load the real dataset ----------
DATA_PATH = Path(__file__).parent / "data" / "raw" / "pems04.npz"
START_TIMESTAMP = "2018-01-01 00:00:00"  # reconstructed as in the team notebook
SAMPLE_MINUTES = 5
FLOW_CHANNEL, OCC_CHANNEL, SPEED_CHANNEL = 0, 1, 2

@st.cache_data(show_spinner="Loading PEMS04 dataset...")
def load_pems04(path_string):
    npz = np.load(path_string)
    traffic = npz["data"]
    timestamps = pd.date_range(
        start=START_TIMESTAMP,
        periods=traffic.shape[0],
        freq=f"{SAMPLE_MINUTES}min",
    )
    return traffic, timestamps

DATA_AVAILABLE = DATA_PATH.exists()
if DATA_AVAILABLE:
    traffic, timestamps = load_pems04(str(DATA_PATH))
    flow = traffic[:, :, FLOW_CHANNEL]
    occupancy = traffic[:, :, OCC_CHANNEL]
    speed = traffic[:, :, SPEED_CHANNEL]
    num_steps, num_sensors, num_channels = traffic.shape
else:
    traffic = flow = occupancy = speed = timestamps = None
    num_steps, num_sensors, num_channels = 0, 307, 3

# ---------- Sidebar ----------
st.sidebar.title("🚦 Traffic Lab")
st.sidebar.caption("PEMS04 · Traffic-flow forecasting")
page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Traffic Prediction", "Sensor Explorer", "Model Comparison"],
)
st.sidebar.divider()
if DATA_AVAILABLE:
    st.sidebar.success("PEMS04 dataset loaded successfully")
else:
    st.sidebar.error("Dataset not found. Expected data/raw/pems04.npz")

# ---------- Chart helper ----------
def flow_chart(times, values, title, show_range_slider=False):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=times, y=values, mode="lines",
        name="Traffic flow", line=dict(width=2.2)
    ))
    fig.update_layout(
        title=title,
        xaxis_title="Time",
        yaxis_title="Traffic flow (dataset units)",
        template="plotly_white",
        height=420,
        margin=dict(l=10, r=10, t=50, b=10),
    )
    if show_range_slider:
        fig.update_xaxes(rangeslider_visible=True)
    return fig

# ---------- Overview ----------
if page == "Overview":
    st.markdown("""
    <div class="hero">
      <h1>Traffic Forecasting Dashboard</h1>
      <p>Explore traffic patterns and generate short-term traffic-flow forecasts from the PEMS04 dataset.</p>
    </div>
    """, unsafe_allow_html=True)

    if DATA_AVAILABLE:
        st.success("The dashboard is now reading the real PEMS04 dataset.")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Sensors", f"{num_sensors:,}")
        c2.metric("Time steps", f"{num_steps:,}")
        c3.metric("Sampling interval", "5 min")
        c4.metric("Forecast horizon", "15 min")

        st.caption(
            f"Time range: {timestamps[0]:%d %b %Y, %H:%M} — "
            f"{timestamps[-1]:%d %b %Y, %H:%M}. "
            "Timestamps are reconstructed from the notebook's assumed start date and 5-minute sampling interval."
        )
        st.subheader("Network-wide traffic flow")
        network_mean = np.nanmean(flow, axis=1)
        st.plotly_chart(flow_chart(timestamps, network_mean, "Mean flow across all 307 sensors", True), width="stretch")
    else:
        st.error("I couldn't find data/raw/pems04.npz. Please check the folder structure.")

    st.subheader("Project workflow")
    st.markdown("**Historical traffic data → Feature construction → Trained model → 15-minute forecast**")
    st.markdown("Models in this project: **Random Forest** (classical ML) and **STGCN** (spatial-temporal graph model).")

# ---------- Prediction (still not connected yet) ----------
elif page == "Traffic Prediction":
    st.title("🔮 Traffic Prediction")
    st.write("The real dataset is loaded. Model inference will be connected in the next development step.")
    if DATA_AVAILABLE:
        with st.form("prediction_form"):
            col1, col2 = st.columns(2)
            with col1:
                sensor = st.selectbox("Sensor ID", list(range(num_sensors)), index=46)
            with col2:
                model_name = st.selectbox("Model", ["Random Forest", "STGCN"])
            submitted = st.form_submit_button("Prepare prediction", type="primary", width="stretch")
        if submitted:
            st.session_state["last_sensor"] = sensor
            st.session_state["last_model"] = model_name
            st.info(f"Selected Sensor {sensor} and {model_name}. Model prediction integration is our next step.")
            recent_flow = flow[-12:, sensor]
            recent_times = timestamps[-12:]
            st.plotly_chart(flow_chart(recent_times, recent_flow, f"Sensor {sensor} — latest 60 minutes"), width="stretch")
            st.warning("No prediction is shown yet. This page currently displays real history only.")
    else:
        st.error("Dataset is not available.")

# ---------- Sensor Explorer: REAL data ----------
elif page == "Sensor Explorer":
    st.title("🛰️ Sensor Explorer")
    if not DATA_AVAILABLE:
        st.error("Dataset not found. Expected data/raw/pems04.npz")
    else:
        sensor = st.selectbox("Choose sensor", list(range(num_sensors)), index=46)
        st.write(f"Exploring **Sensor {sensor}**")

        col1, col2 = st.columns(2)
        with col1:
            start_date = st.date_input("Start date", value=timestamps[0].date(), min_value=timestamps[0].date(), max_value=timestamps[-1].date())
        with col2:
            end_date = st.date_input("End date", value=timestamps[-1].date(), min_value=timestamps[0].date(), max_value=timestamps[-1].date())

        if start_date > end_date:
            st.error("Start date must be on or before end date.")
        else:
            mask = (timestamps.date >= start_date) & (timestamps.date <= end_date)
            selected_times = timestamps[mask]
            selected_flow = flow[mask, sensor]
            selected_occ = occupancy[mask, sensor]
            selected_speed = speed[mask, sensor]

            st.plotly_chart(flow_chart(selected_times, selected_flow, f"Sensor {sensor} — real traffic flow", True), width="stretch")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Mean flow", f"{np.nanmean(selected_flow):.2f}")
            m2.metric("Maximum flow", f"{np.nanmax(selected_flow):.2f}")
            m3.metric("Mean occupancy", f"{np.nanmean(selected_occ):.2f}")
            m4.metric("Mean speed", f"{np.nanmean(selected_speed):.2f}")

            with st.expander("View the raw measurements for this selection"):
                selected_df = pd.DataFrame({
                    "Timestamp": selected_times,
                    "Flow": selected_flow,
                    "Occupancy": selected_occ,
                    "Speed": selected_speed,
                })
                st.dataframe(selected_df, width="stretch", hide_index=True)
                st.download_button(
                    "Download selected sensor data as CSV",
                    data=selected_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"sensor_{sensor}_traffic.csv",
                    mime="text/csv",
                )

# ---------- Model comparison ----------
elif page == "Model Comparison":
    st.title("📊 Model Comparison")
    results_path = Path(__file__).parent / "results" / "test_metrics_with_stgcn.csv"
    if results_path.exists():
        try:
            results = pd.read_csv(results_path)
            st.write("Loaded the team's result file:")
            st.dataframe(results, width="stretch")
        except Exception as e:
            st.warning(f"Could not read the metrics file: {e}")
    else:
        st.info("The results table will be connected in a later step.")
    st.caption("Model inference is not yet connected to this dashboard.")
