"""End-to-end wall-clock and memory collection for one PyTorch trial."""
from __future__ import annotations

from itertools import count
from pathlib import Path
import os
import platform
import subprocess
import threading
import time
from uuid import uuid4

import psutil
import torch

from .c8 import PHASES, PROTOCOL, environment_fingerprint
from .io import versions


RSS_INTERVAL_SECONDS = 0.01
_PROCESS_SESSION = uuid4().hex
_TRIAL_NUMBERS = count(1)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _nvidia_driver():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, check=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    drivers = set(result.stdout.split())
    return drivers.pop() if len(drivers) == 1 else None


def _cpu_model():
    info = Path("/proc/cpuinfo")
    if info.is_file():
        for line in info.read_text(encoding="utf-8", errors="replace").splitlines():
            name, _, value = line.partition(":")
            if name.strip() == "model name":
                return value.strip()
    return platform.processor() or platform.machine()


def runtime_environment(device):
    device = torch.device(device)
    gpu = None
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        gpu = {
            "model": properties.name,
            "total_memory_bytes": properties.total_memory,
            "compute_capability": f"{properties.major}.{properties.minor}",
            "driver_version": _nvidia_driver(),
        }
    return {
        "cpu": {
            "model": _cpu_model(),
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(logical=True),
            "ram_bytes": psutil.virtual_memory().total,
        },
        "device_type": device.type,
        "gpu": gpu,
        "torch_num_threads": torch.get_num_threads(),
        "torch_num_interop_threads": torch.get_num_interop_threads(),
        "software": {
            **versions(),
            "torch_runtime_version": str(torch.__version__),
            "cuda_runtime_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
        },
    }


class PeakRSS:
    """Absolute main-process RSS sampled at 10 ms and at phase boundaries."""

    def __init__(self):
        self.process = psutil.Process()
        self.peak = self.process.memory_info().rss
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.lock = threading.Lock()

    def _loop(self):
        while not self.stop_event.wait(RSS_INTERVAL_SECONDS):
            self.mark()

    def start(self):
        self.thread.start()

    def mark(self):
        with self.lock:
            self.peak = max(self.peak, self.process.memory_info().rss)
            return self.peak

    def stop(self):
        self.stop_event.set()
        self.thread.join()


class TrialMeasurement:
    """Measure setup, fit/validation/checkpoint restoration, and full test evaluation."""

    def __init__(self, device):
        self.device = torch.device(device)
        self.environment = runtime_environment(self.device)
        self.timings = {}
        self.peaks = None

    def __enter__(self):
        synchronize(self.device)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        self.process_trial_number = next(_TRIAL_NUMBERS)
        self.rss = PeakRSS()
        self.rss.start()
        self.start_time = self.last_boundary = time.perf_counter()
        return self

    def mark(self, phase):
        position = len(self.timings)
        if position >= len(PHASES) or PHASES[position] != phase:
            raise ValueError(f"Mark each phase once in order: {', '.join(PHASES)}")
        synchronize(self.device)
        boundary = time.perf_counter()
        self.timings[phase] = boundary - self.last_boundary
        self.last_boundary = boundary
        if phase == PHASES[-1]:
            cpu_peak = self.rss.mark()
            cuda = self.device.type == "cuda"
            self.peaks = {
                "peak_cpu_rss_bytes": cpu_peak,
                "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(self.device) if cuda else None,
                "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(self.device) if cuda else None,
                "cpu_measurement": "absolute main-process RSS sampled every 10 ms and at phase boundaries",
                "gpu_measurement": "PyTorch peak allocated bytes on the selected device" if cuda else None,
            }
            self.timings["end_to_end_s"] = boundary - self.start_time
            return cpu_peak
        return self.rss.mark()

    def __exit__(self, exc_type, exc_value, traceback):
        self.rss.stop()

    def record(self):
        if self.peaks is None:
            raise ValueError("Complete the full test phase before exporting measurements")
        return {
            "protocol": PROTOCOL,
            "process_instance": f"{os.getpid()}:{_PROCESS_SESSION}",
            "process_trial_number": self.process_trial_number,
            "environment_id": environment_fingerprint(self.environment),
            "environment": self.environment,
            "timing": dict(self.timings),
            "memory": dict(self.peaks),
        }
