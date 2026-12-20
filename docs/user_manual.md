# User Manual

## Access the Application

- **Local Mode:** Install requirements and compile the C++ engine using the commands in [README.md](../README.md), run `python backend/app.py`, and visit `http://127.0.0.1:5000`.
- **Docker / Cloud Mode:** Build and run [Dockerfile](../Dockerfile) locally on port `8000` or deploy to Azure Container Apps following [README.md](../README.md).

## Run an OpenMP Brute-Force Experiment

1. Choose a character set preset (`Numeric`, `Lowercase`, `Uppercase`, `Alphanumeric`) or select **Custom** and enter unique characters.
2. Enter a short **test password** made only from those characters (do not enter real account passwords).
3. Select `1`, `2`, `4`, `8`, or `Maximum` OpenMP threads (automatically bounded to the host server's CPU limit).
4. Select **Static** or **Dynamic · 64** scheduling and a repeat count (`1`, `3`, or `5`).
5. Review the **Estimated search space** (capped at 250 million) and the live **ML Pre-Run Prediction** box (predicted sequential/OpenMP times, speedup, risk tier, and suggested thread count).
6. Click **Run brute force** and review sequential vs. OpenMP time, speedup, parallel efficiency, throughput, per-worker counts (`T0`, `T1`, …), and the **ML Predicted vs. Actual** comparison banner.
7. Click **Stop** anytime to request cooperative cancellation.

Choose **Run benchmark suite** to run the preset 7-case comparison across keyspaces (`1,000`, `10,000`, `100,000`), supported thread counts, and static vs. dynamic scheduling (3 repetitions per case).

## Using the Continuous ML Pipeline

- Every completed run is automatically persisted to the server's **SQLite** database (`ml_experiments.db`), weighted 3× higher than the initial seed dataset so the model adapts to the host CPU.
- After every **2 live runs**, the pipeline automatically retrains a new versioned `scikit-learn` model (`v1 → v2 → v3 …`) and records its cross-validated $R^2$ and speedup MAE in the **Model version registry** table.
- Click **↻ Retrain now** anytime to trigger a manual retraining run immediately.

## Results, Charts & CSV Export

The four Chart.js graphs and **Experiments** table update automatically after each run and persist in your browser's `localStorage`. Click **↓ Export CSV** to download your experiment table (including min/avg/max durations) for reports and presentations, or **Clear history** to reset browser history.
