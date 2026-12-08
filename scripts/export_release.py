"""Index real logs, export the C.6 manifest and generate the matched Table C8."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import re
import subprocess

from src.archive import C8_DATASETS, C8_METHODS, DATASETS, archive_path, catalog_rows, disjoint_manifest_rows, read_run_catalog, read_split_catalog
from src.c8 import PROTOCOL, c8_trials, summarize_efficiency
from src.io import write_csv, write_json


GENERATED = (
    "disjoint_split_manifest.csv", "benchmark_runs.csv", "c8_per_run.csv",
    "table_c8.csv", "table_c8_statistics.csv", "table_c8_environment.json",
    "release_status.json",
)
C6_DATASETS = ("Review", "MovieLens-1M")


def _performance_index(runs):
    for run in runs:
        log, split = run["log"], run["split"]
        scores = log.get("metrics", {}).get("test", {})
        yield {
            **{key: run[key] for key in ("dataset", "method", "variant", "protocol", "split_id", "repeat_id", "status",
                                         "run_log_path", "log_sha256")},
            "seed_model": run["run_seed"], "seed_forest": log["seeds"].get("seed_forest"),
            "seed_svd": log["seeds"].get("seed_svd"),
            **{f"{part.removesuffix('.csv')}_sha256": digest for part, digest in split["files"].items()},
            "test_roc_auc": scores.get("auc"), "test_macro_f1": scores.get("macro_f1"),
        }


def _csv(rows, output):
    rows = list(rows)
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    write_csv(output, rows, fields)


def export(root, split_catalog, run_catalog, output, repetitions):
    if any((output / name).exists() for name in GENERATED):
        raise FileExistsError("Choose a fresh output directory for this export")
    issues = []
    try:
        splits = read_split_catalog(split_catalog, root)
    except (OSError, ValueError) as error:
        splits = {}
        issues.append(f"Fixed split catalog: {error}")
    disjoint = disjoint_manifest_rows(splits)
    _csv(disjoint, output / "disjoint_split_manifest.csv")
    c6_verified = {row["dataset"] for row in disjoint
                   if row["outer_split_id"] and (row["split_seed"] != "" or row["context_split_seed"] != "")
                   and row["outer_split_seed"] != ""}
    if set(C6_DATASETS) - c6_verified:
        issues.append("Missing matched C.6 splits and seed records for " + ", ".join(sorted(set(C6_DATASETS) - c6_verified)))

    runs = []
    if splits:
        try:
            runs = read_run_catalog(run_catalog, root, splits)
        except (OSError, ValueError) as error:
            issues.append(f"Per-run log catalog: {error}")
    _csv(_performance_index(runs), output / "benchmark_runs.csv")
    main_sbed = Counter(run["dataset"] for run in runs if run["status"] == "ok"
                        and (run["method"], run["variant"], run["protocol"]) == ("SBED", "full", "shared")
                        and run["log"]["seeds"].get("seed_forest") is not None
                        and run["log"]["seeds"].get("seed_svd") is not None
                        and (run["split"]["split_seed"] != "" or run["split"]["outer_split_seed"] != ""))
    missing_main = [f"{dataset} {main_sbed[dataset]}/{repetitions}" for dataset in DATASETS
                    if main_sbed[dataset] < repetitions]
    if missing_main:
        issues.append("Missing archived SBED Shared benchmark runs: " + ", ".join(missing_main))

    c8_ready = False
    trials = []
    try:
        trials, environments = c8_trials(runs)
        _csv(trials, output / "c8_per_run.csv")
        numeric, formatted = summarize_efficiency(trials, repetitions)
    except ValueError as error:
        issues.append(str(error))
    else:
        _csv(numeric, output / "table_c8_statistics.csv")
        _csv(formatted, output / "table_c8.csv")
        environment_id = trials[0]["environment_id"]
        write_json(output / "table_c8_environment.json", {
            "protocol": PROTOCOL, "environment_id": environment_id,
            "environment": environments[environment_id], "matched_repetitions": repetitions,
            "memory_units": "MiB (bytes / 2^20)",
            "peak_cpu_scope": "absolute main-process RSS at 10-ms samples and phase boundaries",
            "peak_gpu_scope": "PyTorch max_memory_allocated on the selected CUDA device",
        })
        c8_ready = True
    status = {
        "benchmark_archive_ready": not issues, "table_c8_exported": c8_ready,
        "required_c8_runs": len(C8_DATASETS) * len(C8_METHODS) * repetitions,
        "validated_c8_records": len(trials), "indexed_benchmark_logs": len(runs),
        "indexed_disjoint_splits": len(disjoint), "issues": issues,
    }
    write_json(output / "release_status.json", status)
    return status


def verify_commit(root, commit, split_catalog, run_catalog, generated):
    """Check that the cited Git tree contains the validated logs and edge files."""
    root = root.resolve()
    required = {path.resolve().relative_to(root).as_posix() for path in (split_catalog, run_catalog)}
    for entry in catalog_rows(split_catalog, ("split_dir", "protocol")):
        directory = archive_path(root, entry["split_dir"])
        names = ["train.csv", "val.csv", "test.csv"]
        if entry["protocol"] == "disjoint":
            names.extend(("context.csv", "supervision.csv"))
        if (directory / "split_manifest.json").is_file():
            names.append("split_manifest.json")
        required.update((directory / name).relative_to(root).as_posix() for name in names)
    for entry in catalog_rows(run_catalog, ("run_log_path",)):
        required.add(archive_path(root, entry["run_log_path"]).relative_to(root).as_posix())
    for name in GENERATED:
        if (generated / name).is_file():
            archived = root / "reproducibility" / name
            if not archived.is_file() or archived.read_bytes() != (generated / name).read_bytes():
                raise ValueError(f"Archive the verified output under reproducibility/{name}")
            required.add(f"reproducibility/{name}")
    tree = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", "-z", commit], cwd=root,
        capture_output=True, text=True, check=True,
    )
    missing = required - set(tree.stdout.split("\0"))
    if missing:
        raise ValueError(f"The cited commit is missing {len(missing)} archived files, including {min(missing)}")
    comparison = subprocess.run(
        ["git", "diff", "--quiet", commit, "--", *sorted(required)], cwd=root, capture_output=True,
    )
    if comparison.returncode:
        raise ValueError("The checked files differ from the cited commit")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."),
                        help="Archive root for relative paths inside the catalogs")
    parser.add_argument("--split-catalog", type=Path, default=Path("reproducibility/split_catalog.csv"))
    parser.add_argument("--run-catalog", type=Path, default=Path("reproducibility/run_catalog.csv"))
    parser.add_argument("--out-dir", type=Path, default=Path("reproducibility"))
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--published-commit", help="40-digit GitHub commit for the Data Availability permalink")
    parser.add_argument("--require-complete", action="store_true", help="Exit nonzero if the archive is incomplete")
    args = parser.parse_args()
    if args.repetitions < 2:
        parser.error("Sample SD requires at least two repetitions")
    if args.published_commit and not re.fullmatch("[0-9a-f]{40}", args.published_commit):
        parser.error("Use the full hexadecimal hash of the published commit")
    try:
        status = export(args.root, args.split_catalog, args.run_catalog, args.out_dir, args.repetitions)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Validation report: {args.out_dir / 'release_status.json'}")
    for issue in status["issues"]:
        print(issue)
    if status["benchmark_archive_ready"] and args.published_commit:
        try:
            verify_commit(args.root, args.published_commit, args.split_catalog, args.run_catalog, args.out_dir)
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            parser.error(str(error))
        print(f"Data Availability permalink: https://github.com/wangxiaosong96/SBED/tree/{args.published_commit}/reproducibility")
    if args.require_complete and not status["benchmark_archive_ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
