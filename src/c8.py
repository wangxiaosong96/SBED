"""Validate matched Table C8 trials and calculate sample standard deviations."""
from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
import json
import math
from statistics import mean, stdev

from .archive import C8_DATASETS, C8_METHODS, OUTER_SPLITS


PROTOCOL = "sbed-c8-preprocess-fit-full-test-v1"
PHASES = ("preprocess_setup_s", "fit_validation_s", "test_eval_s")
TIMES = (*PHASES, "end_to_end_s")
MEMORY = ("peak_cpu_rss_bytes", "peak_gpu_allocated_bytes")
METRIC_LABELS = {
    "preprocess_setup_s": "Preprocessing + setup (s)",
    "fit_validation_s": "Training + validation (s)",
    "test_eval_s": "Test evaluation (s)",
    "end_to_end_s": "End-to-end time (s)",
    "peak_cpu_rss_bytes": "Peak CPU RSS (MiB)",
    "peak_gpu_allocated_bytes": "Peak GPU allocation (MiB)",
}


def environment_fingerprint(environment):
    payload = json.dumps(environment, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return sha256(payload.encode("utf-8")).hexdigest()


def _positive_measurement(values, key, path):
    value = values.get(key)
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{path}: missing or invalid {key}")
    if key in MEMORY and type(value) is not int:
        raise ValueError(f"{path}: memory measurements must be integer byte counts")
    return value


def c8_trials(runs):
    trials, environments = [], {}
    for run in runs:
        if not run["include_c8"]:
            continue
        path = run["run_log_path"]
        if run["dataset"] not in C8_DATASETS or run["method"] not in C8_METHODS or run["protocol"] != "shared":
            raise ValueError(f"{path}: Table C8 uses the paper's two datasets, five methods, and Shared protocol")
        log, split = run["log"], run["split"]
        outer_hashes = [split["files"][f"{part}.csv"] for part in OUTER_SPLITS]
        trial = {key: run[key] for key in ("dataset", "method", "variant", "protocol", "repeat_id",
                                          "split_id", "run_seed", "status", "run_log_path", "log_sha256")}
        trial.update(dict(zip((f"{part}_sha256" for part in OUTER_SPLITS), outer_hashes)))
        trial["test_edges"] = split["counts"]["test"][0]
        if trial["status"] != "ok":
            trial["failure_reason"] = log.get("failure_reason", "")
            trials.append(trial)
            continue
        record = log.get("measurement", {})
        if record.get("protocol") != PROTOCOL or record.get("process_trial_number") != 1:
            raise ValueError(f"{path}: collect the new C8 measurement in a fresh process")
        if log.get("test_edges") != trial["test_edges"]:
            raise ValueError(f"{path}: logged evaluation does not cover the full archived test split")
        if not record.get("process_instance"):
            raise ValueError(f"{path}: missing process-instance identifier")
        environment = record.get("environment", {})
        gpu = environment.get("gpu") or {}
        software = environment.get("software") or {}
        if (environment.get("device_type") != "cuda" or not gpu.get("model")
                or not gpu.get("total_memory_bytes") or not gpu.get("driver_version")
                or not (environment.get("cpu") or {}).get("model") or not software.get("platform")
                or not software.get("python") or not software.get("torch_runtime_version")
                or not software.get("cuda_runtime_version")):
            raise ValueError(f"{path}: C8 needs the actual CPU, CUDA GPU, driver, and software metadata")
        environment_id = environment_fingerprint(environment)
        if record.get("environment_id") != environment_id:
            raise ValueError(f"{path}: environment fingerprint does not match its metadata")
        timing = {key: _positive_measurement(record.get("timing", {}), key, path) for key in TIMES}
        if not math.isclose(timing["end_to_end_s"], sum(timing[key] for key in PHASES), rel_tol=1e-7, abs_tol=1e-8):
            raise ValueError(f"{path}: end-to-end duration does not match the three measured stages")
        memory = {key: _positive_measurement(record.get("memory", {}), key, path) for key in MEMORY}
        trial.update(environment_id=environment_id, process_instance=record["process_instance"], **timing, **memory)
        trial["test_roc_auc"] = log["metrics"]["test"]["auc"]
        trial["stopped_epoch"] = log.get("stopped_epoch")
        environments[environment_id] = environment
        trials.append(trial)
    return trials, environments


def summarize_efficiency(trials, repetitions=5):
    """Produce a complete matched table or raise an explicit incompleteness error."""
    if repetitions < 2:
        raise ValueError("At least two runs are needed for a sample SD")
    groups = defaultdict(dict)
    for run in trials:
        key = (run["dataset"], run["method"])
        label = run["repeat_id"]
        if label in groups[key]:
            raise ValueError(f"Duplicate Table C8 repeat ID for {key}: {label}")
        if run["status"] != "ok":
            raise ValueError(f"{key}, repeat {label}: {run['status']}. Archive failures and resolve incomplete groups.")
        groups[key][label] = run
    counts = [f"{dataset}/{method} {len(groups[(dataset, method)])}/{repetitions}"
              for dataset in C8_DATASETS for method in C8_METHODS
              if len(groups[(dataset, method)]) != repetitions]
    if counts:
        raise ValueError("Incomplete Table C8 groups: " + ", ".join(counts))
    if len({run["environment_id"] for run in trials}) != 1:
        raise ValueError("Table C8 needs one matched hardware and software environment")
    if len({run["process_instance"] for run in trials}) != len(trials):
        raise ValueError("Table C8 requires a separate process for every timed trial")

    def pairing(group):
        keys = ("split_id", "train_sha256", "val_sha256", "test_sha256", "run_seed")
        return {repeat: tuple(run[key] for key in keys) for repeat, run in group.items()}

    numbers, presentation = [], []
    for dataset in C8_DATASETS:
        reference = pairing(groups[(dataset, C8_METHODS[0])])
        for method in C8_METHODS:
            group = groups[(dataset, method)]
            if pairing(group) != reference:
                raise ValueError(f"{dataset}/{method}: mismatched split IDs, edge hashes, or seeds")
            if len({run["variant"] for run in group.values()}) != 1:
                raise ValueError(f"{dataset}/{method}: the variant differs between repetitions")
            row = {"dataset": dataset, "method": method, "n": repetitions}
            formatted = {"Dataset": dataset, "Method": method}
            for key, label in METRIC_LABELS.items():
                scale = 2**20 if key in MEMORY else 1
                values = [run[key] / scale for run in group.values()]
                average, sd = mean(values), stdev(values)
                column = key.removesuffix("_bytes") + "_mib" if key in MEMORY else key
                row[f"{column}_mean"] = average
                row[f"{column}_sd"] = sd
                precision = 2 if key in MEMORY else 4
                formatted[label] = f"{average:.{precision}f} ± {sd:.{precision}f}"
            numbers.append(row)
            presentation.append(formatted)
    return numbers, presentation
