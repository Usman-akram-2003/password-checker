"""SQLite-backed Continuous ML Pipeline for predicting crack time & OpenMP speedup."""
from __future__ import annotations

import math
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
AUTO_RETRAIN_EVERY = 2

# Baseline OpenMP benchmark measurements spanning small to large keyspaces
# (target_length, charset_size, search_space, threads, schedule, seq_seconds, par_seconds)
SEED_RUNS: list[tuple[int, int, int, int, str, float, float]] = [
    (3, 10, 1_000, 1, "static", 0.00009, 0.00010),
    (3, 10, 1_000, 2, "static", 0.00009, 0.00024),
    (3, 10, 1_000, 4, "static", 0.00009, 0.00039),
    (3, 10, 1_000, 4, "dynamic", 0.00009, 0.00046),
    (4, 10, 10_000, 1, "static", 0.00048, 0.00050),
    (4, 10, 10_000, 2, "static", 0.00048, 0.00044),
    (4, 10, 10_000, 4, "static", 0.00048, 0.00058),
    (4, 10, 10_000, 4, "dynamic", 0.00048, 0.00072),
    (5, 10, 100_000, 1, "static", 0.00460, 0.00470),
    (5, 10, 100_000, 2, "static", 0.00460, 0.00255),
    (5, 10, 100_000, 4, "static", 0.00460, 0.00155),
    (5, 10, 100_000, 8, "static", 0.00460, 0.00110),
    (5, 10, 100_000, 4, "dynamic", 0.00460, 0.00188),
    (6, 10, 1_000_000, 1, "static", 0.04400, 0.04460),
    (6, 10, 1_000_000, 2, "static", 0.04400, 0.02320),
    (6, 10, 1_000_000, 4, "static", 0.04400, 0.01240),
    (6, 10, 1_000_000, 8, "static", 0.04400, 0.00710),
    (6, 10, 1_000_000, 2, "dynamic", 0.04400, 0.02580),
    (6, 10, 1_000_000, 4, "dynamic", 0.04400, 0.01420),
    (7, 10, 10_000_000, 1, "static", 0.45000, 0.45500),
    (7, 10, 10_000_000, 2, "static", 0.45000, 0.23500),
    (7, 10, 10_000_000, 4, "static", 0.45000, 0.12400),
    (7, 10, 10_000_000, 8, "static", 0.45000, 0.06800),
    (4, 26, 456_976, 2, "static", 0.02050, 0.01100),
    (4, 26, 456_976, 4, "static", 0.02050, 0.00610),
    (5, 26, 11_881_376, 2, "static", 0.54000, 0.28200),
    (5, 26, 11_881_376, 4, "static", 0.54000, 0.14800),
    (3, 62, 238_328, 2, "static", 0.01020, 0.00560),
]


def _extract_features(
    target_length: int,
    charset_size: int,
    search_space: int,
    threads: int,
    schedule: str,
) -> list[float]:
    space = max(1, int(search_space))
    t = max(1, int(threads))
    log_space = math.log10(space)
    log_threads = math.log2(t)
    is_dyn = 1.0 if schedule == "dynamic" else 0.0
    inv_log_space = 1.0 / (log_space + 1.0)
    return [
        log_space,
        float(target_length),
        float(charset_size),
        float(t),
        log_threads,
        is_dyn,
        log_space * log_threads,
        inv_log_space * log_threads,
    ]


def _risk_tier(par_seconds: float, search_space: int) -> str:
    if par_seconds < 0.05 or search_space <= 10_000:
        return "INSTANT"
    if par_seconds < 1.0 or search_space <= 1_000_000:
        return "WEAK"
    if par_seconds < 60.0:
        return "MODERATE"
    return "STRONG"


class ContinuousMLPipeline:
    """Manages SQLite experiment storage, model training, versioning, and live predictions."""

    def __init__(self, data_dir: Path | None = None) -> None:
        base = data_dir or Path(os.environ.get("ML_DATA_DIR", str(ROOT / "backend" / "data")))
        self.data_dir = Path(base)
        self.models_dir = self.data_dir / "models"
        self.db_path = self.data_dir / "ml_experiments.db"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._seq_model: Pipeline | None = None
        self._par_model: Pipeline | None = None
        self._active_version: int = 0
        self._samples_since_retrain: int = 0

        self._init_db()
        self._bootstrap()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    source TEXT NOT NULL,
                    target_length INTEGER NOT NULL,
                    charset_size INTEGER NOT NULL,
                    search_space INTEGER NOT NULL,
                    threads INTEGER NOT NULL,
                    schedule TEXT NOT NULL,
                    seq_seconds REAL NOT NULL,
                    par_seconds REAL NOT NULL,
                    speedup REAL NOT NULL,
                    efficiency REAL NOT NULL,
                    predicted_par_seconds REAL,
                    predicted_speedup REAL
                );
                CREATE TABLE IF NOT EXISTS model_versions (
                    version INTEGER PRIMARY KEY AUTOINCREMENT,
                    trained_at TEXT NOT NULL,
                    trigger TEXT NOT NULL,
                    sample_count INTEGER NOT NULL,
                    live_samples INTEGER NOT NULL,
                    seq_r2 REAL NOT NULL,
                    par_r2 REAL NOT NULL,
                    speedup_mae REAL NOT NULL,
                    artifact_path TEXT NOT NULL
                );
                """
            )

    def _bootstrap(self) -> None:
        with self._lock:
            with self._connect() as conn:
                count = conn.execute("SELECT COUNT(*) FROM experiments").fetchone()[0]
                if count == 0:
                    now = datetime.now(timezone.utc).isoformat()
                    conn.executemany(
                        """
                        INSERT INTO experiments (
                            created_at, source, target_length, charset_size, search_space,
                            threads, schedule, seq_seconds, par_seconds, speedup, efficiency
                        ) VALUES (?, 'seed', ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        [
                            (
                                now,
                                length,
                                csize,
                                space,
                                threads,
                                sched,
                                seq_s,
                                par_s,
                                seq_s / par_s,
                                (seq_s / par_s) / threads,
                            )
                            for length, csize, space, threads, sched, seq_s, par_s in SEED_RUNS
                        ],
                    )
                latest = conn.execute(
                    "SELECT version, artifact_path FROM model_versions ORDER BY version DESC LIMIT 1"
                ).fetchone()

            if latest and Path(latest["artifact_path"]).is_file():
                bundle = joblib.load(latest["artifact_path"])
                self._seq_model = bundle["seq_model"]
                self._par_model = bundle["par_model"]
                self._active_version = int(latest["version"])
            else:
                self.train(trigger="seed")

    def train(self, trigger: str = "manual") -> dict:
        """Train new Ridge regression pipelines on all SQLite experiments and save versioned artifact."""
        with self._lock:
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT source, target_length, charset_size, search_space,
                           threads, schedule, seq_seconds, par_seconds
                    FROM experiments
                    WHERE seq_seconds > 0 AND par_seconds > 0
                    """
                ).fetchall()

            X = np.array(
                [
                    _extract_features(
                        r["target_length"],
                        r["charset_size"],
                        r["search_space"],
                        r["threads"],
                        r["schedule"],
                    )
                    for r in rows
                ],
                dtype=float,
            )
            y_seq = np.log10(np.array([r["seq_seconds"] for r in rows], dtype=float) + 1e-6)
            y_par = np.log10(np.array([r["par_seconds"] for r in rows], dtype=float) + 1e-6)
            # Weight real live cloud measurements 3x higher so the model adapts to this host
            weights = np.array([3.0 if r["source"] == "live" else 1.0 for r in rows], dtype=float)
            live_count = int(sum(1 for r in rows if r["source"] == "live"))

            seq_pipe = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=0.1))])
            par_pipe = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=0.1))])

            splits = max(2, min(5, len(rows)))
            cv = KFold(n_splits=splits, shuffle=True, random_state=42)
            pred_seq_cv = cross_val_predict(seq_pipe, X, y_seq, cv=cv)
            pred_par_cv = cross_val_predict(par_pipe, X, y_par, cv=cv)

            seq_r2 = float(r2_score(y_seq, pred_seq_cv))
            par_r2 = float(r2_score(y_par, pred_par_cv))

            actual_speedup = np.array([r["seq_seconds"] / r["par_seconds"] for r in rows], dtype=float)
            pred_seq_sec = np.maximum(1e-6, (10.0 ** pred_seq_cv) - 1e-6)
            pred_par_sec = np.maximum(1e-6, (10.0 ** pred_par_cv) - 1e-6)
            pred_speedup = np.clip(pred_seq_sec / pred_par_sec, 0.05, 64.0)
            speedup_mae = float(mean_absolute_error(actual_speedup, pred_speedup))

            seq_pipe.fit(X, y_seq, reg__sample_weight=weights)
            par_pipe.fit(X, y_par, reg__sample_weight=weights)

            now = datetime.now(timezone.utc).isoformat()
            with self._connect() as conn:
                next_ver = (
                    conn.execute("SELECT COALESCE(MAX(version), 0) + 1 FROM model_versions").fetchone()[0]
                )
                artifact_path = self.models_dir / f"model_v{next_ver}.joblib"
                joblib.dump(
                    {
                        "version": next_ver,
                        "trained_at": now,
                        "seq_model": seq_pipe,
                        "par_model": par_pipe,
                    },
                    artifact_path,
                )
                conn.execute(
                    """
                    INSERT INTO model_versions (
                        version, trained_at, trigger, sample_count, live_samples,
                        seq_r2, par_r2, speedup_mae, artifact_path
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        next_ver,
                        now,
                        trigger,
                        len(rows),
                        live_count,
                        seq_r2,
                        par_r2,
                        speedup_mae,
                        str(artifact_path),
                    ),
                )

            self._seq_model = seq_pipe
            self._par_model = par_pipe
            self._active_version = int(next_ver)
            self._samples_since_retrain = 0
            return self.status()

    def predict(
        self,
        target_length: int,
        charset_size: int,
        threads: int,
        schedule: str,
        max_cpu_threads: int | None = None,
    ) -> dict:
        """Predict sequential time, parallel time, speedup, risk tier, and optimal threads."""
        with self._lock:
            if self._seq_model is None or self._par_model is None:
                self.train(trigger="seed")
            assert self._seq_model is not None and self._par_model is not None

            space = int(charset_size) ** int(target_length)
            feats = np.array(
                [_extract_features(target_length, charset_size, space, threads, schedule)],
                dtype=float,
            )
            seq_sec = float(max(1e-6, (10.0 ** float(self._seq_model.predict(feats)[0])) - 1e-6))
            par_sec = float(max(1e-6, (10.0 ** float(self._par_model.predict(feats)[0])) - 1e-6))
            speedup = float(min(max(seq_sec / par_sec, 0.05), max(1, threads) * 1.5))
            efficiency = float(speedup / max(1, threads))

            cap = max(1, max_cpu_threads or (os.cpu_count() or 1))
            candidates = sorted({1, 2, 4, 8, cap} & set(range(1, cap + 1)))
            best_t = threads
            best_par = par_sec
            for t in candidates:
                cand_feats = np.array(
                    [_extract_features(target_length, charset_size, space, t, schedule)],
                    dtype=float,
                )
                cand_par = float(max(1e-6, (10.0 ** float(self._par_model.predict(cand_feats)[0])) - 1e-6))
                if cand_par < best_par:
                    best_par = cand_par
                    best_t = t

            return {
                "model_version": self._active_version,
                "search_space": space,
                "predicted_seq_seconds": seq_sec,
                "predicted_par_seconds": par_sec,
                "predicted_speedup": speedup,
                "predicted_efficiency": efficiency,
                "risk_level": _risk_tier(par_sec, space),
                "recommended_threads": best_t,
            }

    def record_experiment(
        self,
        *,
        target_length: int,
        charset_size: int,
        search_space: int,
        threads: int,
        schedule: str,
        seq_seconds: float,
        par_seconds: float,
        speedup: float,
        efficiency: float,
    ) -> dict:
        """Persist a real OpenMP measurement and auto-retrain when the pipeline threshold is reached."""
        with self._lock:
            prediction = self.predict(target_length, charset_size, threads, schedule)
            now = datetime.now(timezone.utc).isoformat()
            with self._connect() as conn:
                conn.execute(
                    """
                    INSERT INTO experiments (
                        created_at, source, target_length, charset_size, search_space,
                        threads, schedule, seq_seconds, par_seconds, speedup, efficiency,
                        predicted_par_seconds, predicted_speedup
                    ) VALUES (?, 'live', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        now,
                        target_length,
                        charset_size,
                        search_space,
                        threads,
                        schedule,
                        seq_seconds,
                        par_seconds,
                        speedup,
                        efficiency,
                        prediction["predicted_par_seconds"],
                        prediction["predicted_speedup"],
                    ),
                )

            self._samples_since_retrain += 1
            retrained = False
            if self._samples_since_retrain >= AUTO_RETRAIN_EVERY:
                self.train(trigger="auto")
                retrained = True

            speedup_error = abs(speedup - prediction["predicted_speedup"])
            return {
                "predicted_seq_seconds": prediction["predicted_seq_seconds"],
                "predicted_par_seconds": prediction["predicted_par_seconds"],
                "predicted_speedup": prediction["predicted_speedup"],
                "actual_speedup": speedup,
                "speedup_abs_error": speedup_error,
                "risk_level": prediction["risk_level"],
                "model_version_used": prediction["model_version"],
                "active_model_version": self._active_version,
                "retrained": retrained,
            }

    def status(self) -> dict:
        """Return active model metadata, DB sample counts, and recent version history."""
        with self._lock:
            with self._connect() as conn:
                total_samples = conn.execute("SELECT COUNT(*) FROM experiments").fetchone()[0]
                live_samples = conn.execute(
                    "SELECT COUNT(*) FROM experiments WHERE source = 'live'"
                ).fetchone()[0]
                versions = [
                    dict(row)
                    for row in conn.execute(
                        """
                        SELECT version, trained_at, trigger, sample_count, live_samples,
                               seq_r2, par_r2, speedup_mae
                        FROM model_versions
                        ORDER BY version DESC
                        LIMIT 8
                        """
                    ).fetchall()
                ]
            latest = versions[0] if versions else None
            return {
                "active_version": self._active_version,
                "algorithm": "scikit-learn Ridge Regression Pipeline (Log-Keyspace & Amdahl Features)",
                "storage": "SQLite (ml_experiments.db) + versioned Joblib artifacts",
                "total_samples": int(total_samples),
                "live_samples": int(live_samples),
                "seed_samples": int(total_samples - live_samples),
                "auto_retrain_every": AUTO_RETRAIN_EVERY,
                "pending_for_retrain": self._samples_since_retrain,
                "latest_metrics": latest,
                "versions": versions,
            }

    def recent_experiments(self, limit: int = 25) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, source, target_length, charset_size, search_space,
                       threads, schedule, seq_seconds, par_seconds, speedup, efficiency,
                       predicted_par_seconds, predicted_speedup
                FROM experiments
                ORDER BY id DESC
                LIMIT ?
                """,
                (max(1, min(limit, 100)),),
            ).fetchall()
            return [dict(row) for row in rows]
