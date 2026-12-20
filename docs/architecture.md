# Architecture

## System Overview

```text
Browser (HTML / CSS / JS, Chart.js, localStorage history)
       │ HTTPS (Azure Container Apps) or HTTP (127.0.0.1:5000 locally)
       ▼
Gunicorn (--workers 1 --threads 8) + Flask API (backend/app.py)
       │  ├── Input validation, single-active-job guard (HTTP 429), job polling, stop flag
       │  ├── Subprocess argv + local .stop file ──► C++17 Engine (build/password_engine)
       │  │                                             ├── Sequential enumeration loop
       │  │                                             └── OpenMP shared-memory loop
       │  └── Continuous ML Pipeline (backend/ml_pipeline.py)
       │         ├── SQLite DB (backend/data/ml_experiments.db)
       │         └── Versioned scikit-learn Ridge pipelines (model_vN.joblib)
```

In production on **Microsoft Azure Container Apps**, the application runs inside a Linux Docker container (`python:3.12-slim` with `g++`/`libgomp`) configured with **`2.0 vCPUs` / `4 GiB RAM`** and **scale `0–1` replicas**. Running Gunicorn with `--workers 1 --threads 8` ensures that job creation (`POST /api/jobs`) and status polling (`GET /api/jobs/<id>`) always share the same in-memory `jobs` registry while handling concurrent requests cleanly.

## Candidate Representation

For alphabet length $b$ and target length $L$, the keyspace is $b^L$ (capped at `250,000,000`). An integer index $i \in [0, b^L - 1]$ is converted on demand to a candidate string via repeated base-$b$ division (`candidate_at()`), avoiding any pre-allocated candidate list. Candidate ordering follows the supplied alphabet with the rightmost character changing fastest.

## Sequential Path

`sequential_search()` loops from index `0` upward, materializes one candidate at a time, increments its counter, and exits immediately upon matching the target or observing the cooperative `.stop` file. Timing uses `std::chrono::steady_clock`.

## OpenMP Path & Synchronization

`parallel_search()` configures the requested thread team and runtime schedule (`omp_sched_static` or `omp_sched_dynamic` with chunk size `64`), then enters `#pragma omp parallel`:
- `#pragma omp single` captures `actual = omp_get_num_threads()`.
- Each thread increments a private `local_count` on the stack and writes `work_by_thread[tid]` once after the loop, avoiding false sharing and per-candidate atomic contention.
- `#pragma omp for schedule(runtime)` assigns unique loop indices across threads (zero duplicate evaluations).
- `std::atomic<uint64_t> best` (initialized to `search_space`) stores the lowest matching index via `compare_exchange_weak`; workers skip candidate generation for any index `i >= best`.

Because workers run concurrently, threads processing higher indices may test additional candidates before observing `best`, so parallel candidate counts can exceed sequential counts for early targets.

## Continuous ML Pipeline (`backend/ml_pipeline.py`)

- **Persistence (SQLite):** `ml_experiments.db` stores `experiments` (28 baseline seed measurements + live completed OpenMP runs) and `model_versions` (audit history of every trained model version).
- **Model:** Two `scikit-learn` `Pipeline([StandardScaler(), Ridge(alpha=0.1)])` regressors predicting $\log_{10}(T_{\text{seq}})$ and $\log_{10}(T_{\text{par}})$ from 8 engineered features capturing keyspace size, Amdahl thread scaling, dynamic scheduling cost, and small-keyspace OpenMP startup overhead.
- **Continuous Retraining:** Live runs are weighted **3×** higher than seed rows so the model adapts to the cloud host CPU. Every **2 live runs** (or via `POST /api/ml/retrain`), the pipeline computes 5-fold cross-validated $R^2$ and speedup MAE, saves `model_vN.joblib`, inserts a row into `model_versions`, and hot-swaps the active in-memory model.

## API Endpoints & Bounds

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | `GET` | Serves the responsive dashboard UI |
| `/api/system` | `GET` | Reports host `cpu_threads`, engine readiness, search cap, and active ML version |
| `/api/jobs` | `POST` | Validates payload, enforces 1 active job (`429` if busy), launches background OpenMP run |
| `/api/jobs/<id>` | `GET` | Returns job status, averaged metrics, and `ml` predicted-vs-actual comparison |
| `/api/jobs/<id>/stop` | `POST` | Creates job-specific `.stop` file for cooperative cancellation |
| `/api/ml/predict` | `POST` | Returns live pre-run predicted times, speedup, risk tier, and suggested thread count |
| `/api/ml/status` | `GET` | Returns active model version, SQLite sample counts, CV metrics, and version registry |
| `/api/ml/retrain` | `POST` | Manually triggers continuous ML retraining and promotes a new model version |
| `/api/db/experiments` | `GET` | Returns recent experiments persisted in SQLite |

Validation is enforced in both Flask and the C++ engine: max keyspace `250,000,000`, max password length `12` bytes, max charset `256` unique bytes, threads in `[1, 2 * cpu_count]`, schedule in `{static, dynamic}`, and repetitions in `[1, 10]`.
