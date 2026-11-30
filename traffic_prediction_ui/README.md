# Traffic Forecasting UI — Prototype

A Streamlit prototype for the PEMS04 traffic-flow prediction project.

## Current status
- UI navigation and page layout are implemented.
- Sensor/model selectors and forecast-origin selector are implemented.
- Plotly charts are implemented using **synthetic demo data**.
- Model inference is **not connected yet**.
- The Model Comparison page contains initial figures from the currently shared notebook/review; verify these against the finalized notebook.

## Run locally

1. Install Python 3.10+.
2. Open Terminal in this folder.
3. Create and activate a virtual environment:

   ```bash
   python -m venv venv
   source venv/bin/activate
   ```

4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

5. Start the app:

   ```bash
   streamlit run app.py
   ```

Streamlit will open the dashboard in your browser.

## Next integration steps
1. Add the dataset and saved model artifacts.
2. Implement dataset loading and timestamp/sensor selection.
3. Reproduce the notebook's Random Forest feature construction exactly.
4. Load the saved pipeline and validate UI predictions against notebook predictions.
5. Add STGCN inference, ensuring the expected all-sensor tensor and adjacency matrix are reconstructed.
6. Replace all demo charts/values with dataset-backed values.
