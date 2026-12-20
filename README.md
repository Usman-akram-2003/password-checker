# Brute Force Password Cracking via OpenMP

A Parallel and Distributed Computing (PDC) benchmark web application that compares **sequential** vs. **OpenMP shared-memory parallel** brute-force password cracking in C++17, paired with a **SQLite + scikit-learn Continuous ML Pipeline** and Docker support for cloud deployment (e.g., Microsoft Azure Container Apps).

The C++17 engine cracks a user-supplied **test password** from a user-selected character set over a bounded keyspace (`b^L <= 250,000,000`), reporting execution time, candidate counts, per-thread work distribution, throughput, speedup, and parallel efficiency while continuously training an ML model to predict crack times, speedup, and optimal thread counts.

## Screenshots

### Dashboard Overview & System Status
![Dashboard Overview](docs/screenshots/01-dashboard-hero.png)

### Brute-Force Configuration, Live Execution & Speedup Metrics
![Live Execution and OpenMP Worker Breakdown](docs/screenshots/02-live-execution.png)

### Continuous ML Pipeline & Model Version Registry
![Continuous ML Pipeline and Model Version Registry](docs/screenshots/03-continuous-ml-pipeline.png)

### Performance Charts & Experiment History
![Performance Charts and Experiment History](docs/screenshots/04-charts-and-history.png)

## Features

- **Real C++17 / OpenMP Parallelism:** Compares sequential enumeration against `#pragma omp parallel` and `#pragma omp for schedule(runtime)` with zero pre-allocated candidate lists (on-demand base-$b$ index conversion).
- **Configurable Experiments:** Choose Numeric, Lowercase, Uppercase, Alphanumeric, or Custom charsets; `1`, `2`, `4`, `8`, or `Max` threads; `static` or `dynamic` (chunk 64) scheduling; and `1`, `3`, or `5` repetitions.
- **Lock-Free Coordination & Worker Telemetry:** Thread-private counters avoid false sharing and atomic contention inside the hot loop, while `std::atomic<uint64_t>` compare-exchange safely publishes the winning match index.
- **Continuous ML Pipeline (SQLite + scikit-learn):**
  - Live pre-run ML prediction of sequential time, OpenMP parallel time, speedup, password risk tier, and suggested thread count.
  - Predicted vs. actual comparison after every completed run.
  - Automatically retrains every **2 live runs** (plus one-click **Retrain now**), weighting live measurements 3× higher, logging 5-fold cross-validated $R^2$/MAE, and saving versioned `.joblib` artifacts in the **Model Version Registry**.
- **7-Case Benchmark Suite & Export:** One-click suite across keyspaces, thread counts, and schedules, interactive Chart.js charts, local browser history, CSV export, and cooperative Stop cancellation.

The search space is `character_set_size ^ password_length`, capped at **250,000,000 candidates**, max **12-byte** target length, and max **256** unique charset characters (validated in both Flask and C++).

## Tech Stack

- **C++17 + OpenMP** (`cl /openmp:llvm` on Windows or `g++ -fopenmp` on Linux), **CMake 3.20+**, **CTest**
- **Python 3.12+**, **Flask 3.x**, **Gunicorn** (Linux production WSGI)
- **SQLite**, **scikit-learn**, **NumPy**, **Joblib**
- **HTML / CSS / JavaScript**, **Chart.js**
- **Docker** (ready for Azure Container Apps, AWS App Runner, or any Linux container host)

## Build & Run Locally (Windows)

```powershell
python -m pip install -r requirements.txt
```

**Option A — CMake (MinGW-w64 GCC with OpenMP):**
```powershell
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
ctest --test-dir build --output-on-failure
```

**Option B — Visual Studio x64 (`vcvars64.bat` with `/openmp:llvm`):**
```powershell
cmd /c '"C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul && cl /EHsc /O2 /std:c++17 /openmp:llvm /Iinclude src\main.cpp src\search.cpp /Fe:build\password_engine.exe && cl /EHsc /O2 /std:c++17 /openmp:llvm /Iinclude tests\test_engine.cpp src\search.cpp /Fe:build\engine_tests.exe'
.\build\engine_tests.exe
```

**Start the dashboard:**
```powershell
python backend\app.py
```
Open http://127.0.0.1:5000.

### Command-Line Engine
```powershell
.\build\password_engine.exe --target 999999 --charset 0123456789 --threads 4 --schedule static --limit 250000000
```

## Docker & Cloud Deployment

The [Dockerfile](Dockerfile) compiles the Linux C++/OpenMP binary (`g++ -O3 -fopenmp`), runs `ctest`, installs Flask + scikit-learn + Gunicorn, and listens on port `8000` (`--workers 1 --threads 8`).

**Run locally with Docker:**
```bash
docker build -t password-checker .
docker run -p 8000:8000 password-checker
```

**Deploy to Azure Container Apps (using Azure Container Registry):**
```powershell
az login
az acr login --name <your-acr-name>
docker build --platform linux/amd64 -t <your-acr-name>.azurecr.io/openmp-brute-force:v1 .
docker push <your-acr-name>.azurecr.io/openmp-brute-force:v1
az containerapp up `
  --name openmp-brute-force `
  --resource-group openmp-rg `
  --location eastus `
  --ingress external `
  --target-port 8000 `
  --image <your-acr-name>.azurecr.io/openmp-brute-force:v1
az containerapp update `
  --name openmp-brute-force `
  --resource-group openmp-rg `
  --cpu 2.0 --memory 4.0Gi `
  --min-replicas 0 --max-replicas 1
```

## Benchmark Highlights

- **Local 16-thread host (`999999`, 1,000,000 numeric candidates, static):** `1T: 0.99×` → `2T: 1.93×` (`96.6%`) → `4T: 3.60×` (`90.0%`) → **`8T: 6.94×` (`86.7%` efficiency)**
- **Azure Container Apps (`2.0 vCPUs`, `999999`, 2 threads, static):** `34.01 ms` sequential vs. `17.91 ms` parallel — **`1.90×` speedup (`94.9%` efficiency)**
- **Continuous ML Pipeline:** Auto-retrains every 2 live runs (`v1 → v2 → v3 → v4`), predicting `8.14 ms` (`6.49×`) vs. actual `10.78 ms` (`6.10×`) on 8 threads and recommending `1T` for tiny keyspaces (`731`) where OpenMP overhead dominates.

## Project Structure

```text
Dockerfile                     Linux C++/OpenMP + Python/Gunicorn container build
.dockerignore                  Excludes local binaries and runtime data
CMakeLists.txt                 CMake build and CTest configuration
backend/app.py                 Flask API, validation, concurrency guard, ML endpoints
backend/ml_pipeline.py         SQLite DB, scikit-learn Ridge pipeline, model registry
frontend/index.html            Dashboard layout (OpenMP + Continuous ML Pipeline)
frontend/css/style.css         Responsive dark dashboard theme
frontend/css/suite.css         Benchmark suite and ML pipeline styles
frontend/js/dashboard.js       API client, live ML predictions, charts, history, CSV export
include/search.h               Search engine types and interface
src/main.cpp                   CLI and JSON result entry point
src/search.cpp                 Base-b candidate enumeration and OpenMP implementation
tests/test_engine.cpp          Search correctness and work-count assertions
docs/architecture.md           System, OpenMP, cloud, and ML pipeline architecture
docs/project_report.md         PDC course project report with local & cloud results
docs/user_manual.md            Dashboard and experiment guide
docs/viva_preparation.md       PDC, OpenMP, cloud, and ML viva Q&A guide
docs/screenshots/              Live dashboard screenshots
```

## Safety and Scope

This is an educational PDC algorithm and ML demonstration. The only target is the plaintext test password entered into the app; no cryptographic hash cracking, external account access, network attacks, dictionaries, or leaked credentials exist in the application.
