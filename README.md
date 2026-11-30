# Short-Term Traffic Flow Prediction on PEMS04

Forecasting traffic flow 15 minutes ahead for 307 highway sensors in the San Francisco Bay Area, using classical tree-based models and a custom PyTorch spatio-temporal graph convolutional network (STGCN). The repo contains the full analysis notebook, saved models and metrics, and a Streamlit dashboard for running the best model on historical data.

**Headline result:** on the held-out test period, Hist Gradient Boosting (MAE 20.38) and Random Forest (MAE 20.49) beat the persistence baseline (MAE 24.68) by about 17%, and also beat the STGCN (MAE 22.48), at a fraction of the training cost.

```
 raw PEMS04 ──► data checks & EDA ──► sensor graph + DTW similarity
 (16,992 × 307 × 3)                          │
                                             ▼
        60-min history (12 steps) ──► supervised features ──► 7 classical models + STGCN
        + 3 nearest neighbours                                         │
        + calendar features                                            ▼
                                                  chronological 70/15/15 evaluation
                                                                       │
                                                     best model ──► Streamlit app
```

---

## Contents

- [Dataset](#dataset)
- [Repository layout](#repository-layout)
- [Method](#method)
- [Results](#results)
- [Getting started](#getting-started)
- [Streamlit app](#streamlit-app)
- [Limitations and notes](#limitations-and-notes)

---

## Dataset

PEMS04 comes from the Caltrans Performance Measurement System (PeMS), California District 4.

| Property | Value |
|---|---|
| Sensors | 307 |
| Period | 2018-01-01 to 2018-02-28 (59 days) |
| Resolution | 5 minutes (288 steps/day, 16,992 steps total) |
| Channels | flow (vehicles), occupancy, speed |
| Array shape | `[16992, 307, 3]` in `data/raw/pems04.npz` |
| Road graph | 340 edges with distances in metres (`data/raw/distance.csv`: `from, to, cost`) |

The `.npz` file contains no timestamps. The notebook reconstructs them by assuming the first sample is `2018-01-01 00:00:00` at a fixed 5-minute step.

**Data-quality checks** (all in the notebook): no missing values and no negative readings. IQR outliers average 0.16% (flow), 3.2% (occupancy) and 7.0% (speed) per sensor. Runs of 12 or more identical readings (one hour) flag 73 sensors for flow, 69 for occupancy and 70 for speed. These are flagged but not removed, since they may be real traffic conditions.

---

## Repository layout

```
.
├── Project/                         # Main analysis (source of truth for results)
│   ├── notebooks/
│   │   └── final_traffic_prediction.ipynb
│   ├── data/
│   │   ├── raw/pems04.npz, distance.csv
│   │   ├── spatial_distance_matrix.{csv,npy}
│   │   ├── dtw_distance_matrix.{csv,npy}
│   │   └── traffic_data_0.csv       # single-sensor time-series export
│   ├── models/
│   │   ├── best_traffic_model.joblib   # Random Forest pipeline (Git LFS, ~150 MB)
│   │   ├── stgcn_traffic_model.pt      # STGCN weights + scaling stats + adjacency
│   │   └── model_metadata.json         # feature columns, neighbours, window settings
│   └── results/                     # metrics, predictions, figures (see below)
│
├── traffic_prediction_ui/           # Streamlit dashboard
│   ├── app.py                       # entry point
│   ├── rf_predictor.py              # loads model/data, runs one prediction
│   ├── feature_engineering.py       # rebuilds the notebook's feature row
│   ├── requirements.txt
│   ├── data/ models/ results/       # copies of the artefacts the app needs
│   ├── updated_app.py, updatedapp.py  # earlier/alternate app versions
│   └── README.md
│
└── .gitattributes                   # Git LFS rules
```

Key files in `Project/results/`:

| File | Contents |
|---|---|
| `validation_metrics*.csv`, `test_metrics*.csv` | Model benchmarks (`*_with_stgcn` includes STGCN) |
| `feature_ablation.csv` | Feature-group ablation on the Random Forest |
| `model_error_comparison.csv` | MAE by peak/off-peak and weekday/weekend, per model |
| `best_model_test_predictions.csv`, `stgcn_test_predictions.csv` | Per-sensor actual vs predicted flow |
| `stgcn_training_history.csv` | STGCN loss and validation MAE per epoch |
| `nearest_spatial_neighbors.csv`, `nearest_dtw_neighbors.csv` | Neighbour tables |
| `supervised_features*.csv` | Generated feature tables (Git LFS) |
| `*_distance_matrix.png`, `sensor_connectivity_graph.png` | Figures |

---

## Method

### 1. Sensor graph and similarity

- **Spatial graph.** The 340 road links are treated as an undirected weighted graph. All-pairs shortest-path distances give a 307 × 307 matrix. Of the 94,249 ordered sensor pairs, 57,409 are connected and 36,840 are not, because the supplied network has several disconnected groups and isolated sensors.
- **Nearest neighbours.** The three nearest connected sensors for each sensor are stored in `model_metadata.json`. Sensors with fewer than three reachable neighbours are padded with `-1`.
- **DTW similarity.** Each sensor's average daily flow profile (training period only) is standardised, then compared with Dynamic Time Warping (Sakoe-Chiba radius 12). Hierarchical clustering is used for exploration. The Pearson correlation between spatial distance and DTW distance is about 0.02, so physical proximity and traffic-pattern similarity are close to unrelated. DTW is not used as a model feature.

### 2. Forecasting task

Predict a sensor's **flow 15 minutes ahead** (3 steps) from the **previous 60 minutes** (12 steps).

Each example has 92 columns:

| Group | Count | Description |
|---|---:|---|
| Sensor ID | 1 | One-hot encoded |
| Own history | 36 | Flow, occupancy and speed for the last 12 steps |
| Rolling flow stats | 4 | Mean, std, min, max over the window |
| Neighbour flow | 36 | Last 12 flow values from each of 3 nearest neighbours |
| Calendar | 15 | Hour, minute, day of week, month, day of month, week of year, weekend flag, plus sin/cos encodings |

### 3. Data split

Forecast origins are sampled every 3 steps (15 minutes apart) and split **chronologically by target time**, never randomly. All 307 sensors are included at each origin.

| Split | Time range | Origins | Sensor-level examples |
|---|---|---:|---:|
| Train | first 70% | 195 | 59,865 |
| Validation | next 15% | 65 | 19,955 |
| Test | last 15% (about 9 days) | 65 | 19,955 |
| **Total** | | **325** | **99,775** |

Preprocessing (median imputation, one-hot encoding, scaling) is fitted on the training set only. The best model is chosen on **validation MAE**, not test.

### 4. Models

**Baselines and classical models** (scikit-learn, `random_state=42`): Persistence (last observed flow), Decision Tree, Random Forest, Gradient Boosting (Huber loss), Hist Gradient Boosting, AdaBoost, and PCA (95% variance) followed by a Decision Tree.

The selected Random Forest uses `n_estimators=120, max_depth=22, min_samples_leaf=3, max_features=0.8`.

**STGCN** (PyTorch, written from scratch):

- Two blocks, each: gated temporal convolution (kernel 3, GLU) → graph convolution → gated temporal convolution, with a residual connection and batch norm.
- Graph convolution uses a Gaussian-weighted adjacency (σ = median edge distance), self-loops, and symmetric normalisation `D^-1/2 A D^-1/2`.
- Prediction head: `32 → 64 → 1` per sensor, using the last time step.
- Input channels are standardised and missing values imputed with training-period statistics.
- Training: AdamW (lr 1e-3, weight decay 1e-4), batch size 8, masked L1 loss, gradient clipping at 5, up to 100 epochs with patience 15. The best checkpoint (epoch 96, validation MAE 22.13) is restored.

---

## Results

All metrics are in vehicles per 5-minute interval (the dataset's flow units). Lower is better.

### Test set (final 15% of the timeline)

| Model | MAE | RMSE | MAPE % | Train time (s) |
|---|---:|---:|---:|---:|
| **Hist Gradient Boosting** | **20.38** | **31.63** | 13.90 | 15 |
| **Random Forest** (selected on validation) | 20.49 | 31.95 | **13.63** | 105 |
| Gradient Boosting | 21.62 | 33.36 | 15.45 | 155 |
| STGCN | 22.48 | 33.90 | 15.98 | 363 |
| AdaBoost | 24.44 | 35.98 | 20.67 | 214 |
| Persistence | 24.68 | 38.31 | 16.08 | n/a |
| Decision Tree | 27.17 | 41.35 | 17.65 | 7 |
| PCA + Decision Tree | 36.05 | 52.22 | 27.26 | 17 |

On the **validation** set Random Forest is best (MAE 19.89 vs 20.06 for Hist Gradient Boosting), which is why it was saved as the deployed model. The two are close enough that the ranking flips on the test set. Training times depend on hardware and vary between runs.

### What helps the Random Forest (validation MAE)

| Feature set | MAE |
|---|---:|
| Own history + calendar | 19.95 |
| Own history + calendar + neighbours | 19.95 |
| Own history only | 21.00 |

Calendar features give a clear gain. Adding neighbour flows gives no measurable gain in this setup.

### Where the Random Forest struggles (test MAE)

| Peak (07-10h, 16-19h) | Off-peak | Weekday | Weekend |
|---:|---:|---:|---:|
| 26.68 | 18.30 | 21.30 | 17.80 |

Errors are also uneven across sensors: Sensor 194 is best (MAE about 3.6), Sensor 134 is the median (about 19.2) and Sensor 202 is worst (about 57.8). Peak windows are fixed analysis windows, not detected from the data.

---

## Getting started

### 1. Clone with Git LFS

Large files (the 150 MB model and the generated feature tables) are stored with Git LFS. Without it you will get small text pointer files instead of the real data.

```bash
git lfs install
git clone https://github.com/AnusharajS/t1-ml-project.git
cd t1-ml-project
git lfs pull        # if the files still look like pointers
```

### 2. Reproduce the analysis

Requires Python 3.10+.

```bash
python -m venv venv && source venv/bin/activate
pip install numpy pandas scipy scikit-learn matplotlib seaborn plotly dash \
            networkx tslearn torch joblib jupyter
cd Project/notebooks
jupyter notebook final_traffic_prediction.ipynb
```

Run the notebook from `Project/notebooks/`, because paths are relative (`../data/raw`, `../results`, `../models`). Running it overwrites the files in `results/` and `models/`. The DTW step is the slowest part of the preprocessing, and the notebook trains STGCN on CPU if no GPU is available.

---

## Streamlit app

```bash
cd traffic_prediction_ui
pip install -r requirements.txt
streamlit run app.py
```

| Page | What it does |
|---|---|
| Overview | Project summary and workflow |
| Traffic Prediction | Pick a sensor and a historical origin time, run the Random Forest, and compare the 15-minute-ahead prediction with the recorded value |
| Sensor Explorer | Sensor history view (currently synthetic demo data) |
| Model Comparison | Random Forest vs STGCN test MAE/RMSE (currently hard-coded values) |

The prediction page rebuilds the exact feature row used in the notebook (`feature_engineering.py`) and loads `models/best_traffic_model.joblib`. It is a **historical backtest, not a live feed**: the selected time is snapped to the nearest 5-minute timestamp in the dataset. STGCN inference is not wired into the app yet.

**Compatibility tip:** the model is a pickled scikit-learn pipeline, so load it with the same scikit-learn version that saved it. If loading fails or warns, pin the version you trained with in `requirements.txt`.

---

## Limitations and notes

- **Sampled training data.** To keep memory manageable, examples are drawn at 15-minute-spaced origins (195 training snapshots), not every 5-minute step. A model trained on all origins may score differently, and STGCN in particular sees only 195 graph snapshots.
- **Single horizon.** Only the 15-minute-ahead target is modelled.
- **Short history.** The dataset covers only 59 days, so seasonal effects and holidays are not captured.
---

## Acknowledgements

Traffic data: Caltrans Performance Measurement System (PeMS), California Department of Transportation.
