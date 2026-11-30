import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta

from rf_predictor import load_rf_assets, predict_sensor_at_origin


@st.cache_resource
def load_project_data():
    return load_rf_assets()


traffic, timestamps, model, metadata = load_project_data()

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

# ---------- Sidebar ----------
st.sidebar.title("🚦 Traffic Lab")
st.sidebar.caption("PEMS04 · Traffic-flow forecasting")
page = st.sidebar.radio(
    "Navigate",
    ["Overview", "Traffic Prediction", "Sensor Explorer", "Model Comparison"],
)
st.sidebar.divider()


# ---------- Demo data helpers ----------
def demo_history(sensor_id: int, start: datetime, points: int = 12):
    """Temporary synthetic history for layout testing only."""
    times = [start - timedelta(minutes=5 * (points - 1 - i)) for i in range(points)]
    rng = np.random.default_rng(sensor_id + int(start.timestamp()) % 1000)
    base = 180 + (sensor_id % 35) * 3
    vals = base + 24 * np.sin(np.linspace(-1.5, 1.5, points)) + rng.normal(0, 9, points)
    return pd.DataFrame({"time": times, "flow": np.maximum(vals, 0)})

def history_chart(df, predicted=None, prediction_time=None, title="Traffic flow"):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["time"], y=df["flow"], mode="lines+markers",
        name="Historical flow", line=dict(width=3)
    ))
    if predicted is not None and prediction_time is not None:
        fig.add_trace(go.Scatter(
            x=[prediction_time], y=[predicted], mode="markers",
            name="Forecast (+15 min)", marker=dict(size=13, symbol="diamond")
        ))
        fig.add_trace(go.Scatter(
            x=[df["time"].iloc[-1], prediction_time],
            y=[df["flow"].iloc[-1], predicted], mode="lines",
            name="Forecast segment", line=dict(dash="dash", width=2)
        ))
    fig.update_layout(
        title=title, xaxis_title="Time", yaxis_title="Traffic flow",
        template="plotly_white", height=390, margin=dict(l=10, r=10, t=45, b=10),
        legend=dict(orientation="h", y=1.12, x=0)
    )
    return fig

# ---------- Overview ----------
if page == "Overview":
    st.markdown("""
    <div class="hero">
      <h1>Traffic Forecasting Dashboard</h1>
      <p>Explore traffic patterns and generate short-term traffic-flow forecasts from the PEMS04 dataset.</p>
    </div>
    """, unsafe_allow_html=True)


    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sensors", "307")
    c2.metric("Sampling interval", "5 min")
    c3.metric("Lookback window", "60 min")
    c4.metric("Forecast horizon", "15 min")

    st.subheader("Project workflow")
    st.markdown("""
    **Historical traffic data → Feature construction → Trained model → 15-minute forecast**

    The interface will support the team's trained classical ML model and STGCN model.
    """)

    left, right = st.columns([1.25, 1])
    with left:
        st.subheader("Traffic pattern preview")
        demo_start = datetime(2018, 1, 20, 10, 0)
        demo_df = demo_history(46, demo_start)
        st.plotly_chart(history_chart(demo_df, title="Example sensor traffic history"), width="stretch")
    with right:
        st.subheader("Models")
        st.markdown("""
        - **Random Forest** — selected classical ML model
        - **STGCN** — spatial-temporal graph model
        """)
        

# ---------- Prediction ----------
elif page == "Traffic Prediction":

    st.title("🔮 Traffic Prediction")
    st.write(
        "Select a sensor and a historical time to predict traffic flow "
        "15 minutes into the future."
    )

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            sensor = st.selectbox(
                "Sensor ID",
                list(range(metadata["num_sensors"])),
                index=46
            )

        with col2:
            forecast_origin = st.datetime_input(
                "Forecast origin",
                value=datetime(2018, 1, 20, 10, 0)
            )

        submitted = st.form_submit_button(
            "Generate prediction",
            type="primary",
            width="stretch"
        )

    if submitted:

        try:

            # Generate prediction using the REAL Random Forest model
            result = predict_sensor_at_origin(
                traffic=traffic,
                timestamps=timestamps,
                model=model,
                metadata=metadata,
                sensor_id=sensor,
                origin_time=forecast_origin
            )

            # Extract results
            predicted_flow = result["predicted_flow"]
            actual_flow = result["actual_flow"]
            origin_time = result["origin_time"]
            target_time = result["target_time"]

            st.session_state["last_sensor"] = sensor
            st.session_state["last_origin"] = origin_time

            # ---------- Results ----------
            st.subheader("Forecast Results")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Predicted Traffic Flow",
                f"{predicted_flow:.2f}"
            )

            col2.metric(
                "Actual Traffic Flow",
                f"{actual_flow:.2f}"
            )

            col3.metric(
                "Forecast Horizon",
                "+15 minutes"
            )

            # Calculate prediction error
            error = predicted_flow - actual_flow

            st.write(f"**Prediction Error:** {error:.2f}")

            st.write(f"**Sensor:** {sensor}")

            st.write(f"**Forecast origin:** {origin_time}")

            st.write(f"**Predicted time:** {target_time}")

            # ---------- Historical Traffic Graph ----------

            flow_channel = int(metadata["flow_channel"])

            origin_index = timestamps.get_indexer(
                [origin_time]
            )[0]

            start_index = max(0, origin_index - 11)

            history = traffic[
                start_index:origin_index + 1,
                sensor,
                flow_channel
            ]

            history_times = timestamps[
                start_index:origin_index + 1
            ]

            history_df = pd.DataFrame({
                "time": history_times,
                "flow": history
            })

            st.subheader("Historical Traffic & Prediction")

            st.plotly_chart(
                history_chart(
                    history_df,
                    predicted=predicted_flow,
                    prediction_time=target_time,
                    title=f"Sensor {sensor} — Real Traffic Forecast"
                ),
                width="stretch"
            )

            # ---------- Model Performance for this prediction ----------

            st.subheader("Prediction Accuracy")

            col1, col2 = st.columns(2)

            col1.metric(
                "Absolute Error",
                f"{abs(error):.2f}"
            )

            if actual_flow != 0:

                percentage_error = (
                    abs(error) / abs(actual_flow)
                ) * 100

                col2.metric(
                    "Percentage Error",
                    f"{percentage_error:.2f}%"
                )

            else:

                col2.metric(
                    "Percentage Error",
                    "N/A"
                )

            st.success(
                "Prediction successfully generated using the trained Random Forest model."
            )

        except Exception as e:

            st.error(f"Prediction failed: {e}")

# ---------- Sensor Explorer ----------
elif page == "Sensor Explorer":
    st.title("🛰️ Sensor Explorer")
    sensor = st.selectbox("Choose sensor", list(range(307)), index=46)
    st.write(f"Exploring **Sensor {sensor}**")
    st.caption("Sensor metadata, neighbour relationships, and real traffic plots will be populated from the project's files.")

    df = demo_history(sensor, datetime(2018, 1, 20, 10, 0), points=36)
    st.plotly_chart(history_chart(df, title=f"Sensor {sensor} — demo history"), width="stretch")
    

    col1, col2, col3 = st.columns(3)
    col1.metric("Demo average flow", f"{df.flow.mean():.1f}")
    col2.metric("Demo maximum flow", f"{df.flow.max():.1f}")
    col3.metric("Demo minimum flow", f"{df.flow.min():.1f}")

# ---------- Model comparison ----------
elif page == "Model Comparison":
    st.title("📊 Model Comparison")
    

    # Notebook results currently discussed with the team; placeholders until verified from final notebook.
    results = pd.DataFrame({
        "Model": ["Random Forest", "STGCN"],
        "Test MAE": [20.489, 22.475],
        "Test RMSE": [31.954, 33.898],
    })
   
    st.dataframe(results, hide_index=True, width="stretch")

    fig = go.Figure()
    fig.add_trace(go.Bar(x=results["Model"], y=results["Test MAE"], name="MAE"))
    fig.add_trace(go.Bar(x=results["Model"], y=results["Test RMSE"], name="RMSE"))
    fig.update_layout(barmode="group", template="plotly_white", height=400, yaxis_title="Error")
    st.plotly_chart(fig, width="stretch")

   
