# Brute Force Password Cracking via OpenMP

## Abstract

This Parallel and Distributed Computing (PDC) course project implements a bounded brute-force password cracking benchmark and deploys it to **Microsoft Azure Container Apps** alongside a **Continuous Machine Learning (ML) Pipeline**. A C++17 engine cracks a user-supplied test password over a user-selected character set, comparing a sequential baseline against an OpenMP shared-memory parallel loop while reporting execution time, candidate counts, per-thread work distribution, throughput, speedup, and parallel efficiency. A Flask/Gunicorn backend manages execution, persists live benchmark measurements to SQLite, and runs a scikit-learn continuous retraining pipeline that predicts crack time, speedup, and optimal thread count before execution and automatically retrains versioned models as new cloud runs arrive. The system operates strictly on user-supplied test passwords and does not interact with external accounts, credential stores, or cryptographic hashes.

**Cloud Deployment Target:** Containerized for Microsoft Azure Container Apps (`2.0 vCPUs`, `4 GiB RAM`, scale `0–1`).

---

## 1. Introduction

Exhaustive brute-force keyspace enumeration is a classic data-parallel workload in Parallel and Distributed Computing: a finite keyspace can be partitioned cleanly across CPU cores while exposing real-world parallel overheads such as thread-team startup, scheduling policy trade-offs, and shared-state synchronization. OpenMP provides a portable, directive-based API for shared-memory parallelism in C++. Pairing the C++/OpenMP engine with a containerized web dashboard on Microsoft Azure and a continuous ML pipeline turns the engine into an end-to-end cloud-hosted PDC system whose runtime behavior is both measurable and learnable over time.

---

## 2. Problem Statement

A sequential brute-force cracker tests candidate strings one by one in deterministic order. Two central questions arise:
1. **Parallel Performance:** How does a shared-memory OpenMP implementation alter execution time, per-thread work distribution, speedup, and efficiency across varying keyspace sizes, thread counts, and scheduling strategies?
2. **Cloud Deployment & Continuous Learning:** How can this native C++/OpenMP engine be packaged and served reliably in the cloud while using live execution data to continuously train and improve an ML predictor for crack time and optimal thread count?

---

## 3. Project Objectives

- Implement and benchmark sequential vs. OpenMP shared-memory brute-force cracking in C++17.
- Allow users to vary character set, test password, OpenMP thread count, scheduling policy (`static` vs. `dynamic`), and repetition count.
- Track actual thread participation and per-worker candidate counts safely without lock contention.
- Compute speedup, parallel efficiency, and throughput from real `std::chrono::steady_clock` measurements.
- Integrate a **SQLite-backed Continuous ML Pipeline** (`scikit-learn`) that predicts crack time, expected speedup, risk tier, and recommended thread count before each run and automatically retrains versioned models on live runs.
- Containerize the Linux C++/OpenMP + Python stack with Docker and deploy it live to **Microsoft Azure Container Apps** with multi-vCPU execution and scale-to-zero.
- Enforce strict educational bounds (250,000,000 candidate cap, 12-byte password length cap, plaintext test inputs only).

---

## 4. Scope

The engine searches plaintext sample passwords over a bounded alphabet (`b^L <= 250,000,000`, `L <= 12`, `b <= 256`). It does not crack password hashes, access external accounts, perform network attacks, or ingest leaked credentials. The live Azure deployment enforces a single active benchmark at a time (`HTTP 429` if busy) to protect CPU measurement integrity and prevent resource abuse.

---

## 5. Literature Review

The project applies foundational PDC and MLOps concepts:
- **Shared-Memory Data Parallelism (OpenMP):** Compiler directives (`#pragma omp parallel`, `#pragma omp for schedule(runtime)`) create thread teams and partition independent loop iterations across logical processors in a shared address space.
- **Amdahl's Law & Parallel Overhead:** Ideal speedup with $N$ processors and parallel fraction $P$ is bounded by $1 / ((1 - P) + P/N)$. On very small keyspaces, thread-team creation and barrier synchronization outweigh compute savings, causing slowdowns; on larger keyspaces, compute dominates and near-linear scaling emerges.
- **Lock-Free Coordination:** Thread-private counters eliminate false sharing and atomic contention inside the hot loop, while compare-and-exchange (`std::atomic::compare_exchange_weak`) safely publishes the winning match index.
- **Continuous ML Pipeline:** Persisting live telemetry to a database, retraining regularized regression models on log-transformed scaling features, tracking cross-validated $R^2$/MAE across versioned artifacts, and hot-swapping updated models adapts predictions directly to the host cloud hardware.

---

## 6. Technologies Used

| Technology | Purpose |
|---|---|
| **C++17** | On-demand base-$b$ candidate generation, high-resolution timers, atomic match state |
| **OpenMP** | Shared-memory thread team, static and dynamic (chunk 64) loop scheduling |
| **CMake & CTest** | Cross-platform Release build configuration and automated engine unit tests |
| **Python 3 / Flask / Gunicorn** | Input validation, job orchestration, cooperative stop signaling, production WSGI serving |
| **SQLite + scikit-learn + Joblib** | Persistent experiment storage, Ridge Regression pipeline, versioned model registry, continuous retraining |
| **HTML / CSS / JavaScript / Chart.js** | Responsive dark dashboard, live ML preview, interactive charts, local history, CSV export |
| **Docker & Microsoft Azure Container Apps** | Linux container build (`python:3.12-slim` + `g++`/`libgomp`), Azure Container Registry, HTTPS serverless hosting (`2.0 vCPUs`, scale `0–1`) |

---

## 7. System Architecture

The browser communicates over HTTPS with **Azure Container Apps**, where Gunicorn (`--workers 1 --threads 8`) serves the Flask API and static dashboard. Flask validates inputs, guards against overlapping CPU benchmarks, and executes the compiled Linux `build/password_engine` binary in a background worker thread. On completion, Flask persists real timings to SQLite (`ml_experiments.db`), compares actual results against the active ML model's prediction, and automatically retrains a new versioned scikit-learn artifact (`model_vN.joblib`) every 2 live runs. Full details are in [architecture.md](architecture.md).

---

## 8. Sequential Algorithm

Let $b$ be the character set size and $L$ be the target password length, yielding a keyspace of $b^L$ integer indices. A single loop iterates from $i = 0$ to $b^L - 1$, converting each index to a base-$b$ string on demand via `candidate_at()` (zero pre-allocated candidate list), comparing against the target, incrementing the count, and exiting immediately on match or stop-file detection.

---

## 9. Parallel Algorithm & OpenMP Implementation

`omp_set_num_threads` configures the requested team size and `omp_set_schedule` selects `omp_sched_static` or `omp_sched_dynamic` (chunk size 64). Inside `#pragma omp parallel`:
- `#pragma omp single` records `actual = omp_get_num_threads()`.
- Each thread maintains a stack-local `local_count` and writes `work_by_thread[tid]` once after the loop, avoiding false sharing and atomic counter contention.
- `#pragma omp for schedule(runtime)` assigns unique indices across workers so no candidate is duplicated.
- A shared `std::atomic<uint64_t> best` (initialized to `search_space`) records the smallest matching index via `compare_exchange_weak`. Workers skip candidate generation for indices `i >= best`.

Because workers run concurrently, threads assigned higher indices may evaluate candidates before observing `best`, which explains why parallel candidate counts can slightly exceed sequential counts when a target lies early in the keyspace.

---

## 10. Cloud Deployment & Continuous ML Pipeline

### 10.1 Docker & Azure Container Apps
- [Dockerfile](../Dockerfile) uses `python:3.12-slim`, installs `build-essential` and `cmake`, compiles the C++17 OpenMP engine natively on Linux (`-O3 -fopenmp`), and runs `ctest --test-dir build --output-on-failure` during the image build.
- The container runs `gunicorn --workers 1 --threads 8 --timeout 180 --bind 0.0.0.0:${PORT} --chdir backend app:app`. Using 1 worker with 8 threads keeps in-memory job polling state consistent across requests.
- Deployed to **Azure Container Apps** (`openmp-rg`, region `eastus`) with **`2.0 vCPUs` / `4 GiB RAM`** and **scale `0–1` replicas** (scales to zero when idle to save credits while providing real multi-core OpenMP execution on demand).

### 10.2 Continuous ML Pipeline (`backend/ml_pipeline.py`)
- **Database:** SQLite (`ml_experiments.db`) stores `experiments` (28 baseline seed measurements + every live completed run) and `model_versions` (audit log of every retrained model).
- **Features:** 8 physically motivated features capturing exponential keyspace growth, Amdahl thread scaling, dynamic scheduling overhead, and small-keyspace thread-startup penalty (`log10(space)`, `length`, `charset_size`, `threads`, `log2(threads)`, `is_dynamic`, `log10(space) * log2(threads)`, `log2(threads) / (log10(space) + 1)`).
- **Models:** Two `scikit-learn` `Pipeline([StandardScaler(), Ridge(alpha=0.1)])` regressors predicting $\log_{10}(T_{\text{seq}})$ and $\log_{10}(T_{\text{par}})$, from which expected speedup, efficiency, password risk tier (`INSTANT`, `WEAK`, `MODERATE`, `STRONG`), and optimal thread count are derived.
- **Continuous Improvement:** Live cloud measurements are weighted **3×** higher than seed rows so the model adapts to the host CPU. Every **2 live runs** (or on clicking **↻ Retrain now**), the pipeline evaluates 5-fold cross-validated $R^2$ and speedup MAE, saves a new versioned artifact (`model_vN.joblib`), logs the version in SQLite, and hot-swaps the active model with zero downtime.

---

## 11. Results and Discussion

### 11.1 Small-Workload Overhead (10,000 Candidates)
On a tiny search space (`9999`, numeric `0–9`, 4 threads, static, 3 repetitions on Windows 11 / MinGW GCC 16.2):
- **Sequential mean:** `0.388 ms` (`25.78M` candidates/s)
- **OpenMP parallel mean (4 threads):** `1.643 ms` (`6.09M` candidates/s, `2,500` candidates/worker)
- **Speedup:** `0.236×` (**Efficiency:** `5.90%`)

This demonstrates a core PDC principle: when total compute time is sub-millisecond, OpenMP thread-team creation and barrier coordination outweigh the parallelized work.

### 11.2 Multi-Core Scaling on a 1,000,000-Candidate Keyspace (Local 16-Thread Host)
Measured with `build/password_engine.exe` (Windows x64 MSVC C++17 `/openmp:llvm`), target `999999`, numeric charset `0–9` (`1,000,000` candidates), static schedule:

| OpenMP Threads | Sequential Time | OpenMP Parallel Time | Speedup | Parallel Efficiency | Work per Thread |
|---:|---:|---:|---:|---:|---|
| 1 | 68.32 ms | 68.85 ms | 0.99× | 99.2% | 1,000,000 × 1 |
| 2 | 68.62 ms | 35.52 ms | **1.93×** | 96.6% | 500,000 × 2 |
| 4 | 68.96 ms | 19.15 ms | **3.60×** | 90.0% | 250,000 × 4 |
| 8 | 69.09 ms | 9.96 ms | **6.94×** | 86.7% | 125,000 × 8 |

As the keyspace grows to 1,000,000 candidates, compute dominates startup overhead and OpenMP achieves near-linear speedup (**6.94×** on 8 threads at **86.7%** efficiency) with perfectly balanced static partitioning.

### 11.3 Live Azure Cloud Measurements (`2.0 vCPUs` Container)
Measured during cloud testing on Azure Container Apps (Linux `g++` `-O3 -fopenmp`, numeric charset `0–9`, 2 threads, static):

| Target | Keyspace | Sequential Time | OpenMP Parallel (2T) | Speedup | Efficiency | Worker Split |
|---|---:|---:|---:|---:|---:|---|
| `99999` | 100,000 | 3.95 ms | 1.59 ms | **2.48×** | 123.8% | `50,000` / `50,000` |
| `999999` (v1 run) | 1,000,000 | 34.01 ms | 17.91 ms | **1.90×** | 94.9% | `500,000` / `500,000` |
| `999999` (v2 run) | 1,000,000 | 34.02 ms | 18.39 ms | **1.85×** | 92.5% | `500,000` / `500,000` |

### 11.4 Continuous ML Pipeline Verification on Azure
- **Smart Thread Recommendation:** For tiny keyspace `731` (1,000 candidates), Model `v1` predicted a `0.30×` slowdown (`75.8 μs` seq vs. `254.2 μs` par) and correctly recommended **`1T`** (sequential). For `99999` and `999999`, it predicted parallel speedup and recommended **`4T`**.
- **Continuous Improvement (`v1 → v2`):**

| Model Version | Trigger | Total Samples | Live Cloud Samples | Cross-Val Par $R^2$ | Speedup MAE |
|---|---|---:|---:|---:|---:|
| `v1` | `SEED` | 28 | 0 | 89.9% | 0.63× |
| `v2` | `AUTO` | 30 | 2 | **91.5%** | 0.68× |

- **Live Prediction Accuracy (`v2` on `999999`, 2 threads):** Predicted `21.55 ms` (`2.01×` speedup) vs. actual measured `18.39 ms` (`1.85×` speedup).

---

## 12. Limitations

- Designed strictly for educational PDC simulation (plaintext comparison over a bounded 250M keyspace, not cryptographic hash cracking).
- Character sets are byte-oriented (ASCII recommended).
- In Azure Container Apps Consumption mode with ephemeral container storage, SQLite data persists across requests while the replica is warm and resets to the seeded baseline (`v1`) after a full scale-to-zero cold recycle unless mounted to an Azure Files volume.
- Dashboard charts rely on the Chart.js CDN.

---

## 13. Future Enhancements

- Mount an **Azure Files** persistent volume (or connect **Azure SQL / PostgreSQL**) so SQLite experiment history and trained model versions persist across container scale-to-zero cold restarts.
- Add optional local SHA-256 hash-matching mode and OpenMP early cancellation (`#pragma omp cancel for`) for early-index matches.
- Add GitHub Actions CI/CD to rebuild and deploy new container revisions automatically on push.

---

## 14. Conclusion

This project demonstrates end-to-end Parallel and Distributed Computing in practice: a genuine C++17 OpenMP brute-force cracking engine showing both small-keyspace overhead (`0.24×`) and strong multi-core speedup (**6.94×** on 8 local threads; **1.90× / 94.9%** on a 2-vCPU Azure container), packaged with Docker, deployed live on **Microsoft Azure Container Apps**, and paired with a **SQLite + scikit-learn Continuous ML Pipeline** that learns from real cloud runs and automatically promotes improved model versions in real time.

---

## 15. References

1. OpenMP Architecture Review Board, *OpenMP API Specifications*, https://www.openmp.org/specifications/
2. GNU Project, *GCC libgomp — GNU Offloading and Multi Processing Runtime Library*, https://gcc.gnu.org/onlinedocs/libgomp/
3. CMake, *CMake Documentation*, https://cmake.org/documentation/
4. Pedregosa et al., *Scikit-learn: Machine Learning in Python*, https://scikit-learn.org/
5. Microsoft Learn, *Azure Container Apps Documentation*, https://learn.microsoft.com/en-us/azure/container-apps/
6. Pallets Projects, *Flask Documentation*, https://flask.palletsprojects.com/
