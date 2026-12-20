# PDC Viva Preparation

## Core Parallel & Distributed Computing Concepts

**What is OpenMP?** An industry-standard API for shared-memory parallel programming in C, C++, and Fortran. Compiler directives (`#pragma omp ...`) and runtime calls create thread teams and distribute loop iterations across CPU cores.

**What is brute-force password cracking in this project?** Exhaustive enumeration of a finite keyspace ($b^L$) to find a user-entered plaintext test password. It is a bounded educational simulation — it does not attack real accounts, hashes, or external services.

**What is sequential vs. parallel processing here?** Sequential processing runs one CPU thread checking indices `0, 1, 2, ...` in order until the target matches. Parallel processing splits the same index range across multiple OpenMP threads simultaneously so each core searches a distinct slice of the keyspace.

**What is shared memory & how do you prevent race conditions?** All threads in the process share memory. Here `best` (the winning index) is a `std::atomic<uint64_t>` updated with lock-free `compare_exchange_weak`, and each worker counts its checks in a stack-local `local_count` before writing once to its own `work_by_thread[tid]` slot. This prevents race conditions, eliminates `critical` sections, and avoids false sharing inside the hot loop.

**Static vs. Dynamic scheduling?** Static scheduling (`omp_sched_static`) divides the keyspace into equal contiguous blocks up front with minimal coordination overhead — ideal when every candidate check takes uniform work. Dynamic scheduling (`omp_sched_dynamic`, chunk 64) hands out small chunks on demand, which helps irregular workloads but adds runtime scheduling overhead on uniform loops.

**What are Speedup, Parallel Efficiency, and Amdahl's Law?**
- **Speedup:** $S = T_{\text{sequential}} / T_{\text{parallel}}$.
- **Parallel Efficiency:** $E = S / N_{\text{actual}}$, measuring how effectively each participating thread was utilized.
- **Amdahl's Law:** $S(N) \le 1 / ((1 - P) + P/N)$, where $1 - P$ is the non-parallelizable fraction (team startup, synchronization, scheduling).

**Why is parallel execution slower on `731` (1,000 candidates) but much faster on `999999` (1,000,000 candidates)?** On tiny keyspaces (~0.1–0.4 ms), OpenMP thread-team creation and barrier overhead cost more than the entire sequential search (yielding ~0.24×–0.33× speedup). On 1,000,000 candidates, computation dominates startup overhead, achieving **1.93× (2T), 3.60× (4T), and 6.94× (8T)** locally and **1.90× (94.9% efficiency)** on our 2-vCPU Azure container.

---

## C++ Engine Implementation Questions

**How is the keyspace represented without running out of RAM?** As integer indices `0 .. b^L - 1`. `candidate_at()` converts any index to a base-$b$ string on the fly using modulo/division, so no candidate array is allocated.

**Why can parallel candidate counts exceed sequential counts?** Workers execute concurrently; threads assigned indices higher than the winning target may check extra candidates before another thread publishes `best`. Once `best` is visible, later candidates are pruned. No index is ever duplicated across threads.

**How does cooperative cancellation work?** Flask creates a job-specific `.stop` file. Both search loops periodically check for it and exit cleanly at loop boundaries rather than abruptly killing threads mid-state.

---

## Cloud Deployment (Docker & Microsoft Azure)

**Why did you deploy on Azure Container Apps instead of a static host or serverless function?** The project executes a compiled native **Linux C++17/OpenMP binary** that needs multiple real CPU cores and consistent in-memory job polling. Azure Container Apps runs our custom Linux Docker container with **`2.0 vCPUs` / `4 GiB RAM`**, provides automatic HTTPS, and scales to zero (`minReplicas: 0`) when idle to stay within free credits.

**Why does `Dockerfile` run `gunicorn --workers 1 --threads 8` and `maxReplicas: 1`?** Active benchmark jobs are stored in Flask's process memory (`jobs` dictionary). Using 1 replica and 1 Gunicorn worker with 8 threads guarantees that `POST /api/jobs` and `GET /api/jobs/<id>` polls always hit the same process memory while still serving concurrent requests smoothly.

**How do you protect the cloud server from CPU oversubscription during multi-user access?** `POST /api/jobs` checks if another benchmark is already `queued` or `running` and returns `HTTP 429` if busy, ensuring clean timing measurements and preventing DoS. Also, the frontend reads the **server's** `cpu_threads` from `/api/system` rather than the visitor's browser core count.

**Why was the Docker image built locally and pushed to ACR instead of using `az containerapp up --source .`?** New Azure Free Trial subscriptions restrict remote ACR Tasks (`TasksOperationsNotAllowed`). Building locally with `docker build --platform linux/amd64` and pushing to Azure Container Registry bypasses that restriction cleanly while still compiling the Linux OpenMP binary and running `ctest` inside the image build.

---

## Continuous ML Pipeline (SQLite & scikit-learn)

**What does your ML model predict?** Before running an OpenMP crack, it predicts **sequential time**, **OpenMP parallel time**, **expected speedup**, **password risk tier** (`INSTANT` / `WEAK` / `MODERATE` / `STRONG`), and the **recommended thread count** (for instance, recommending `1T` for tiny keyspace `731` where OpenMP overhead dominates, and `4T` for `999999`).

**What algorithm and features do you use?** Two `scikit-learn` `Pipeline([StandardScaler(), Ridge(alpha=0.1)])` regressors predicting $\log_{10}(T_{\text{seq}})$ and $\log_{10}(T_{\text{par}})$ using 8 engineered features: `log10(search_space)`, password length, charset size, thread count, `log2(threads)`, schedule flag (`dynamic`), `log10(space) * log2(threads)` (scaling interaction), and `log2(threads) / (log10(space) + 1)` (startup-overhead term). Log-linear Ridge regression extrapolates cleanly across keyspace scales and trains in milliseconds.

**How does the Continuous ML Pipeline achieve continuous improvement?**
1. Every completed cloud OpenMP run is saved to **SQLite** (`ml_experiments.db`) along with its pre-run prediction vs. actual measurement.
2. Live host measurements are weighted **3×** higher than the 28 initial seed rows so the model continuously calibrates to Azure's actual CPU speed.
3. Automatically after every **2 new live runs** (or manually via **↻ Retrain now**), the pipeline evaluates 5-fold cross-validated $R^2$ and speedup MAE, saves a new versioned artifact (`model_vN.joblib`), records the version in `model_versions`, and hot-swaps the active model. On Azure, auto-retraining from `v1` (`SEED`) to `v2` (`AUTO`) improved parallel cross-val $R^2$ from **89.9% → 91.5%**.

---

## Code Map

- `src/search.cpp` / `include/search.h` / `src/main.cpp`: C++17 keyspace validation, base-$b$ candidate generation, sequential baseline, OpenMP parallel loop, CLI & JSON output.
- `tests/test_engine.cpp`: CTest correctness and work-count assertions.
- `backend/app.py`: Flask API, validation, active-job guard, async subprocess orchestration, ML & DB endpoints.
- `backend/ml_pipeline.py`: SQLite database, scikit-learn Ridge pipelines, 5-fold CV evaluation, versioned `.joblib` artifacts, automatic retraining.
- `frontend/index.html`, `frontend/js/dashboard.js`, `frontend/css/`: Responsive dashboard, live ML preview, Model Version Registry, Chart.js graphs, CSV export.
- `Dockerfile` & `.dockerignore`: Linux OpenMP build + CTest verification + Gunicorn production entrypoint for Azure Container Apps.
