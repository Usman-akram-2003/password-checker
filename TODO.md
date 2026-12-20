# Development & Verification Checklist

- [x] Plan and implement bounded C++17 candidate enumeration and sequential baseline.
- [x] Implement OpenMP shared-memory scheduling (`static` / `dynamic`), actual thread reporting, lock-free thread-local counters, atomic `best` match publication, and cooperative `.stop` polling.
- [x] Build Flask API with dual validation, single-active-job concurrency guard (`429`), job pruning, repeated timing summaries, and cooperative stop.
- [x] Build responsive dark dashboard (**Brute Force Password Cracking via OpenMP**) with 7-case benchmark suite, Chart.js graphs, local history, and CSV export.
- [x] Fix frontend/backend edge cases (error lockup, chart color, double HTML-escaping, server CPU count sync for cloud hosts, cancelled repetition summaries).
- [x] Rebuild C++17/OpenMP engine cleanly on Windows x64 (`cl /openmp:llvm`) and verify `engine_tests.exe` + 1/2/4/8-thread scaling up to **6.94×** speedup on 1,000,000 candidates.
- [x] Add SQLite database and scikit-learn **Continuous ML Pipeline** (`backend/ml_pipeline.py`) with live pre-run predictions, predicted-vs-actual tracking, 3× live sample weighting, auto-retraining every 2 live runs, and Model Version Registry UI.
- [x] Containerize with Linux `Dockerfile` (native `g++ -fopenmp` + `ctest` + Gunicorn `--workers 1 --threads 8`) and deploy live to **Microsoft Azure Container Apps** (`2.0 vCPUs`, `4 GiB RAM`, scale `0–1`).
- [x] Verify cloud deployment on Azure Container Apps: confirmed **1.90× speedup (94.9% efficiency)** on 2 threads, live ML predictions, and automatic retraining `v1 (89.9% R²) → v2 (91.5% R²)` with zero console or network errors.
- [x] Capture live dashboard screenshots and embed them in `README.md`.
- [x] Update README, architecture notes, project report, and viva preparation guide with local scaling, cloud deployment, and Continuous ML pipeline results.
