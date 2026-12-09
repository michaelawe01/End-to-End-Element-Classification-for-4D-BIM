"""Shared training-cost instrumentation: wall-clock timing + background
CPU/RAM sampling, wired into each training script around its existing
.fit()/custom-loop call so re-running a script produces both the (re-saved,
architecturally identical) model artifact AND a real cost measurement in
the same pass - no separate re-implementation of each training loop.

Explicitly out of scope (see the report's "scope and limitations" section):
energy consumption (no power-monitoring hardware available) and GPU
utilization (this whole project is CPU-only - no GPU-enabled PyTorch build
loads under this machine's Smart App Control policy, and native-Windows
TensorFlow >= 2.11 doesn't support GPU at all).
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Optional

import psutil

from app.config import DATASET_DIR

COST_REPORT_PATH = DATASET_DIR / "training" / "reports" / "training_cost.json"
_write_lock = threading.Lock()


class ResourceMonitor:
    """Samples this process's CPU% and RSS memory on a background thread
    at a fixed interval, tracking peak/mean - started/stopped around a
    single model's training so each model's number reflects only its own
    training, not whatever else happened to be running on the machine."""

    def __init__(self, interval_s: float = 0.5):
        self.interval_s = interval_s
        self._proc = psutil.Process(os.getpid())
        self._samples_cpu: list[float] = []
        self._samples_mem_mb: list[float] = []
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def _run(self) -> None:
        self._proc.cpu_percent()  # first call always returns 0.0 - primes the interval timer
        while not self._stop_event.is_set():
            self._samples_cpu.append(self._proc.cpu_percent())
            self._samples_mem_mb.append(self._proc.memory_info().rss / (1024 * 1024))
            self._stop_event.wait(self.interval_s)

    def start(self) -> "ResourceMonitor":
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> dict:
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=5)
        cpu = self._samples_cpu or [0.0]
        mem = self._samples_mem_mb or [0.0]
        return {
            "peak_cpu_percent": max(cpu),
            "avg_cpu_percent": sum(cpu) / len(cpu),
            "peak_ram_mb": max(mem),
            "avg_ram_mb": sum(mem) / len(mem),
            "cpu_core_count": os.cpu_count(),
            "n_samples": len(cpu),
        }


def _build_epoch_timing_callback():
    """Only the legacy Keras training path (train_geometry.py) needs this -
    tensorflow is imported lazily here so the torch-only scripts in this
    package (every model in the current report) can import ResourceMonitor/
    write_cost_entry above without requiring a tensorflow install."""
    from tensorflow import keras

    class EpochTimingCallback(keras.callbacks.Callback):
        """Records wall-clock duration of every epoch, for per-epoch mean/
        median/variation and epochs-to-convergence (= however many epochs
        actually ran before EarlyStopping fired, since that callback already
        restores the best weights - the run length itself IS the convergence
        point under this stopping criterion)."""

        def __init__(self):
            super().__init__()
            self.epoch_times: list[float] = []
            self._epoch_start = 0.0

        def on_epoch_begin(self, epoch, logs=None):
            self._epoch_start = time.perf_counter()

        def on_epoch_end(self, epoch, logs=None):
            self.epoch_times.append(time.perf_counter() - self._epoch_start)

    return EpochTimingCallback()


def write_cost_entry(name: str, **fields) -> None:
    """Appends/overwrites this model's entry in the shared cost-report JSON.
    Uses a lock since train_geometry.py can train several models back to
    back within one process - each write should see the others' entries."""
    with _write_lock:
        data = {}
        if COST_REPORT_PATH.exists():
            data = json.loads(COST_REPORT_PATH.read_text())
        data[name] = fields
        COST_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        COST_REPORT_PATH.write_text(json.dumps(data, indent=None))
