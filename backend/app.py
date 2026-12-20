"""Local-only dashboard API for the bounded OpenMP search demonstration."""
from __future__ import annotations

import json
import os
import subprocess
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, jsonify, render_template, request

try:
    from ml_pipeline import ContinuousMLPipeline
except ImportError:
    from backend.ml_pipeline import ContinuousMLPipeline

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "build" / ("password_engine.exe" if os.name == "nt" else "password_engine")
JOB_DIR = ROOT / "backend" / ".jobs"
MAX_CANDIDATES = 250_000_000
MAX_STORED_JOBS = 50
app = Flask(__name__, template_folder="../frontend", static_folder="../frontend", static_url_path="/static")
ml_pipeline = ContinuousMLPipeline()
jobs: dict[str, dict] = {}
jobs_lock = threading.Lock()


def validate_payload(data: dict) -> tuple[str, str, int, str, int]:
    target = data.get("target", "")
    charset = data.get("charset", "")
    if not isinstance(target, str) or not target:
        raise ValueError("Enter a nonempty test password.")
    if not isinstance(charset, str) or not charset:
        raise ValueError("Choose or enter a character set.")
    if len(set(charset)) != len(charset):
        raise ValueError("Character set must not contain duplicate characters.")
    if len(charset) > 256 or len(target) > 12:
        raise ValueError("Use at most 256 characters and a password length of at most 12.")
    if any(char not in charset for char in target):
        raise ValueError("Every test-password character must be in the selected character set.")
    space = len(charset) ** len(target)
    if space > MAX_CANDIDATES:
        raise ValueError(f"Search space is {space:,}; the demo limit is {MAX_CANDIDATES:,} candidates.")
    cpu = os.cpu_count() or 1
    try:
        threads = int(data.get("threads", min(cpu, 4)))
    except (TypeError, ValueError) as exc:
        raise ValueError("Thread count must be a whole number.") from exc
    if not 1 <= threads <= cpu * 2:
        raise ValueError(f"Thread count must be between 1 and {cpu * 2} on this system.")
    schedule = data.get("schedule", "static")
    if schedule not in ("static", "dynamic"):
        raise ValueError("Schedule must be static or dynamic.")
    try:
        repetitions = int(data.get("repetitions", 3))
    except (TypeError, ValueError) as exc:
        raise ValueError("Repetitions must be a whole number.") from exc
    if not 1 <= repetitions <= 10:
        raise ValueError("Choose between 1 and 10 repetitions.")
    return target, charset, threads, schedule, repetitions


@app.get("/")
def index():
    return render_template("index.html")


@app.get("/api/system")
def system_info():
    ml_state = ml_pipeline.status()
    return jsonify({"cpu_threads": os.cpu_count() or 1, "openmp_available": ENGINE.is_file(),
                    "engine_path": str(ENGINE.relative_to(ROOT)).replace("\\", "/"),
                    "search_limit": MAX_CANDIDATES, "experiments": len(jobs),
                    "ml_model_version": ml_state["active_version"],
                    "ml_total_samples": ml_state["total_samples"]})


@app.get("/api/ml/status")
def ml_status():
    return jsonify(ml_pipeline.status())


@app.post("/api/ml/predict")
def ml_predict():
    data = request.get_json(silent=True) or {}
    try:
        if "target" in data and "charset" in data:
            target_length = len(str(data.get("target", "")))
            charset_size = len(str(data.get("charset", "")))
        else:
            target_length = int(data.get("target_length", 0))
            charset_size = int(data.get("charset_size", 0))
        threads = int(data.get("threads", 1))
        schedule = str(data.get("schedule", "static"))
        if not (1 <= target_length <= 12 and 1 <= charset_size <= 256):
            raise ValueError("Invalid target length or character set size.")
        if schedule not in ("static", "dynamic"):
            raise ValueError("Schedule must be static or dynamic.")
        cpu = os.cpu_count() or 1
        threads = max(1, min(threads, cpu * 2))
    except (TypeError, ValueError) as exc:
        return jsonify(error=str(exc)), 400
    return jsonify(ml_pipeline.predict(target_length, charset_size, threads, schedule, max_cpu_threads=cpu))


@app.post("/api/ml/retrain")
def ml_retrain():
    return jsonify(ml_pipeline.train(trigger="manual"))


@app.get("/api/db/experiments")
def db_experiments():
    return jsonify(experiments=ml_pipeline.recent_experiments(limit=30))


def run_job(job_id: str, args: list[str], stop_path: Path, repetitions: int) -> None:
    with jobs_lock:
        jobs[job_id]["status"] = "running"
        jobs[job_id]["started_at"] = datetime.now(timezone.utc).isoformat()
    try:
        results = []
        for _ in range(repetitions):
            proc = subprocess.run([str(ENGINE), *args, "--stop-file", str(stop_path)], cwd=ROOT,
                                  capture_output=True, text=True, timeout=180)
            if proc.returncode != 0:
                raise RuntimeError(proc.stderr.strip() or f"Engine exited with code {proc.returncode}.")
            results.append(json.loads(proc.stdout))
            if results[-1]["sequential"]["cancelled"] or results[-1]["parallel"]["cancelled"]:
                break
        def summarize(key: str) -> dict:
            runs = [row[key] for row in results]
            summary = dict(runs[-1])
            summary["seconds_min"] = min(row["seconds"] for row in runs)
            summary["seconds_max"] = max(row["seconds"] for row in runs)
            summary["seconds"] = sum(row["seconds"] for row in runs) / len(runs)
            summary["candidates"] = sum(row["candidates"] for row in runs) / len(runs)
            summary["throughput"] = summary["candidates"] / summary["seconds"] if summary["seconds"] else 0
            summary["work_by_thread"] = [sum(row["work_by_thread"][i] for row in runs) / len(runs)
                                          for i in range(len(summary["work_by_thread"]))]
            return summary
        cancelled = results[-1]["sequential"]["cancelled"] or results[-1]["parallel"]["cancelled"]
        if cancelled:
            result = dict(results[-1])
            result["repetitions"] = len(results)
        else:
            seq, par = summarize("sequential"), summarize("parallel")
            result = dict(results[-1])
            result["sequential"], result["parallel"] = seq, par
            result["speedup"] = seq["seconds"] / par["seconds"] if par["seconds"] else 0
            result["efficiency"] = result["speedup"] / par["actual_threads"] if par["actual_threads"] else 0
            result["repetitions"] = len(results)
            if seq["seconds"] > 0 and par["seconds"] > 0:
                result["ml"] = ml_pipeline.record_experiment(
                    target_length=int(result["target_length"]),
                    charset_size=int(result["charset_size"]),
                    search_space=int(par["search_space"]),
                    threads=int(par["actual_threads"]),
                    schedule=str(result["schedule"]),
                    seq_seconds=float(seq["seconds"]),
                    par_seconds=float(par["seconds"]),
                    speedup=float(result["speedup"]),
                    efficiency=float(result["efficiency"]),
                )
        with jobs_lock:
            jobs[job_id].update(status="cancelled" if cancelled else "completed",
                                result=result, completed_at=datetime.now(timezone.utc).isoformat())
    except Exception as exc:  # Report a readable job failure to the dashboard.
        with jobs_lock:
            jobs[job_id].update(status="error", error=str(exc), completed_at=datetime.now(timezone.utc).isoformat())
    finally:
        stop_path.unlink(missing_ok=True)


@app.post("/api/jobs")
def start_job():
    if not ENGINE.is_file():
        return jsonify(error="Engine is not built. Follow the CMake build instructions in README.md."), 503
    try:
        target, charset, threads, schedule, repetitions = validate_payload(request.get_json(silent=True) or {})
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    job_id = uuid.uuid4().hex
    JOB_DIR.mkdir(parents=True, exist_ok=True)
    stop_path = JOB_DIR / f"{job_id}.stop"
    args = ["--target", target, "--charset", charset, "--threads", str(threads), "--schedule", schedule,
            "--limit", str(MAX_CANDIDATES)]
    with jobs_lock:
        if any(j["status"] in ("queued", "running") for j in jobs.values()):
            return jsonify(error="Another benchmark is currently running. Wait for it to finish and try again."), 429
        if len(jobs) >= MAX_STORED_JOBS:
            finished_ids = [jid for jid, j in jobs.items() if j["status"] not in ("queued", "running")]
            for old_id in finished_ids[: len(jobs) - MAX_STORED_JOBS + 1]:
                jobs.pop(old_id, None)
        jobs[job_id] = {"id": job_id, "status": "queued", "created_at": datetime.now(timezone.utc).isoformat(),
                        "config": {"target_length": len(target), "charset_size": len(charset), "threads": threads, "schedule": schedule, "repetitions": repetitions}}
    threading.Thread(target=run_job, args=(job_id, args, stop_path, repetitions), daemon=True).start()
    return jsonify(id=job_id, status="queued"), 202


@app.get("/api/jobs/<job_id>")
def job_status(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
        if job is None:
            return jsonify(error="Experiment was not found."), 404
        return jsonify(job)


@app.post("/api/jobs/<job_id>/stop")
def stop_job(job_id: str):
    with jobs_lock:
        if job_id not in jobs:
            return jsonify(error="Experiment was not found."), 404
        if jobs[job_id]["status"] not in ("queued", "running"):
            return jsonify(error="Experiment is already finished."), 409
        JOB_DIR.mkdir(parents=True, exist_ok=True)
        (JOB_DIR / f"{job_id}.stop").touch()
    return jsonify(status="stop_requested")


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    app.run(host=host, port=port, debug=False, threaded=True)
