"""Build, run, and verify a new SBED Appendix C.6 experiment."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
from io import TextIOWrapper
from itertools import zip_longest
from math import isclose, isfinite
import multiprocessing
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

from src.archive import disjoint_manifest_rows, read_split_catalog
from src.config import load_config
from src.data import Edge, coverage_reserve, load_splits, save_edges, validate_splits
from src.io import read_json, sha256, versions, write_csv, write_json


BASE_COMMIT = "247e7a379a804d4be8885044c92608367ae72ff2"
REVIEW_COMMIT = "c946af3bf689228c1885e6abf3a5bb6ff5cdc2fd"
SOURCES = {
    "Review": {
        "slug": "review",
        "filename": "review-cikm2021.txt",
        "source_url": (f"https://raw.githubusercontent.com/huangjunjie-cs/SBGNN/{REVIEW_COMMIT}/"
                       "experiments-data/review-cikm2021.txt"),
        "label_definition": "Use the published signed labels (-1 and +1).",
        "expected_counts": (182, 304, 464, 706),
        "sha256": "cd8312a4ea7b9c5e079ff38ebdf3aadee688fb1f7aa1e0cbd924f9e469b4df8d",
    },
    "MovieLens-1M": {
        "slug": "movielens_1m",
        "filename": "ml-1m.zip",
        "source_url": "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
        "label_definition": "Ratings 4-5 are +1. Ratings 1-3 are -1.",
        "expected_counts": (6040, 3706, 575281, 424928),
        "sha256": "a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20",
        "ratings_member": "ml-1m/ratings.dat",
    },
}
OUTER_SEED = 17
CONTEXT_SEED = 29
REPEATS = 5
PROTOCOLS = ("shared", "disjoint")
VARIANTS = ("full", "no_ec")
ORIGIN = "new_public_benchmark_split"
MEMBERSHIP_FILENAME = "movielens_1m_split_membership.csv.gz"


def source_file(source, directory):
    directory.mkdir(exist_ok=True, parents=True)
    path = directory / source["filename"]
    if not path.is_file():
        print(f"Downloading {source['source_url']}", flush=True)
        with TemporaryDirectory(dir=directory) as work:
            download = Path(work) / path.name
            with urlopen(source["source_url"], timeout=60) as response, download.open("wb") as stream:
                shutil.copyfileobj(response, stream)
            if sha256(download) != source["sha256"]:
                raise ValueError(f"Downloaded source checksum differs from the pinned version: {path.name}")
            download.replace(path)
    if sha256(path) != source["sha256"]:
        raise ValueError(f"Unexpected source checksum: {path}. Supply the exact official source file.")
    return path


def read_source(source, directory):
    path = source_file(source, directory)
    if "ratings_member" in source:
        with ZipFile(path) as archive, archive.open(source["ratings_member"]) as rows:
            edges = []
            for line in rows:
                user, item, rating, _ = line.decode("ascii").strip().split("::")
                value = int(rating)
                if value not in (1, 2, 3, 4, 5):
                    raise ValueError(f"Unexpected MovieLens rating: {value}")
                edges.append(Edge(user, item, 1 if value >= 4 else -1))
    else:
        with path.open(encoding="ascii") as stream:
            header = tuple(map(int, next(stream).split()))
            edges = [Edge(user, item, int(sign)) for user, item, sign in
                     (line.split() for line in stream if line.strip())]
        if header != (182, 304, 1170):
            raise ValueError(f"Unexpected Review header in {path}")
    signs = Counter(edge.sign for edge in edges)
    counts = (len({e.user for e in edges}), len({e.item for e in edges}), signs[1], signs[-1])
    if counts != source["expected_counts"] or sum(counts[2:]) != len(edges):
        raise ValueError(f"Unexpected benchmark counts for {path.name}: {counts}")
    return edges


def outer_parts(edges):
    """Match the reference outer split, computing the held-out union once."""
    rng = np.random.default_rng(OUTER_SEED)
    reserved = coverage_reserve(edges, rng)
    val_ids, test_ids = set(), set()
    for sign in (-1, 1):
        sign_ids = [idx for idx, edge in enumerate(edges) if edge.sign == sign]
        count = max(1, round(len(sign_ids) / 10))
        candidates = [idx for idx in sign_ids if idx not in reserved]
        if len(candidates) < 2 * count:
            raise ValueError("Endpoint coverage leaves too few edges for stratified holdouts")
        shuffled = rng.permutation(candidates)
        val_ids.update(shuffled[:count].tolist())
        test_ids.update(shuffled[count:2 * count].tolist())
    held_out = val_ids | test_ids
    return {"train": [edge for idx, edge in enumerate(edges) if idx not in held_out],
            "val": [edges[idx] for idx in sorted(val_ids)], "test": [edges[idx] for idx in sorted(test_ids)]}


def disjoint_parts(train):
    """Reserve endpoint coverage, then allocate by sign around the 1:1 target."""
    rng = np.random.default_rng(CONTEXT_SEED)
    context_ids = coverage_reserve(train, rng)
    ids_by_sign = {sign: [idx for idx, edge in enumerate(train) if edge.sign == sign]
                   for sign in (-1, 1)}
    minimum = {sign: max(1, sum(idx in context_ids for idx in ids))
               for sign, ids in ids_by_sign.items()}
    upper = {sign: len(ids) - 1 for sign, ids in ids_by_sign.items()}
    if any(minimum[sign] > upper[sign] for sign in (-1, 1)):
        raise ValueError("Endpoint coverage leaves no supervision edges for one sign")
    target = max(round(len(train) / 2), sum(minimum.values()))
    desired_positive = round(target * len(ids_by_sign[1]) / len(train))
    low = max(minimum[1], target - upper[-1])
    high = min(upper[1], target - minimum[-1])
    if low > high:
        raise ValueError("The disjoint allocation cannot retain both signs in both subsets")
    positives = min(max(desired_positive, low), high)
    for sign, quota in ((1, positives), (-1, target - positives)):
        candidates = [idx for idx in ids_by_sign[sign] if idx not in context_ids]
        extra = quota - (len(ids_by_sign[sign]) - len(candidates))
        context_ids.update(rng.permutation(candidates)[:extra].tolist())
    return {
        "context": [edge for idx, edge in enumerate(train) if idx in context_ids],
        "supervision": [edge for idx, edge in enumerate(train) if idx not in context_ids],
    }


def write_row_membership(path, edges, disjoint):
    """Record split assignment by source row, with no endpoints, signs, or ratings."""
    by_pair = {(edge.user, edge.item): (part, edge.sign)
               for part in ("context", "supervision", "val", "test") for edge in disjoint[part]}
    with path.open("wb") as stream, gzip.GzipFile(filename="", mode="wb", fileobj=stream, mtime=0) as compressed:
        with TextIOWrapper(compressed, encoding="ascii", newline="") as text:
            writer = csv.writer(text, lineterminator="\n")
            writer.writerow(("ratings_row", "partition"))
            for line_number, edge in enumerate(edges, start=1):
                part, sign = by_pair.pop((edge.user, edge.item))
                if sign != edge.sign:
                    raise ValueError(f"Split sign differs from the official data at row {line_number}")
                writer.writerow((line_number, part))
    if by_pair:
        raise ValueError("Split has interactions absent from the official data")


def prepare_dataset(dataset, root, sources):
    source = SOURCES[dataset]
    destination = root / "splits" / source["slug"]
    if destination.exists():
        for protocol in PROTOCOLS:
            meta = read_json(destination / protocol / "split_manifest.json")
            if meta["source_sha256"] != source["sha256"] or meta["data_origin"] != ORIGIN:
                raise ValueError(f"Existing split has different provenance: {destination}")
        membership = destination / MEMBERSHIP_FILENAME
        if dataset == "MovieLens-1M" and not membership.is_file():
            splits, _, _, _ = load_splits(destination / "disjoint")
            with TemporaryDirectory(dir=destination) as work:
                staged = Path(work) / MEMBERSHIP_FILENAME
                write_row_membership(staged, read_source(source, sources), splits)
                staged.replace(membership)
        return

    edges = read_source(source, sources)
    outer = outer_parts(edges)
    disjoint = {**outer, **disjoint_parts(outer["train"])}
    outer_id = f"c6-new-v1-outer-{OUTER_SEED}"
    destination.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=destination.parent) as work:
        staged = Path(work) / "splits"
        for protocol, splits in (("shared", outer), ("disjoint", disjoint)):
            directory = staged / protocol
            coverage = validate_splits(splits)
            for name, subset in splits.items():
                save_edges(directory / f"{name}.csv", subset)
            files = {f"{name}.csv": sha256(directory / f"{name}.csv") for name in splits}
            counts = {name: {"total": len(subset), "positive": sum(edge.sign == 1 for edge in subset),
                             "negative": sum(edge.sign == -1 for edge in subset)}
                      for name, subset in splits.items()}
            write_json(directory / "split_manifest.json", {
                "dataset": dataset, "data_origin": ORIGIN,
                "source_path": source["filename"], "source_sha256": source["sha256"],
                "data_provenance": {key: source[key] for key in ("source_url", "label_definition")},
                "protocol": protocol, "outer_split_id": outer_id,
                "split_id": outer_id if protocol == "shared" else f"{outer_id}-context-{CONTEXT_SEED}",
                "outer_split_seed": OUTER_SEED,
                "split_seed": OUTER_SEED if protocol == "shared" else CONTEXT_SEED,
                "context_split_seed": "" if protocol == "shared" else CONTEXT_SEED,
                "requested_context_fraction": "" if protocol == "shared" else 0.5,
                "split_numpy_version": np.__version__, "counts": counts, "coverage": coverage, "files": files,
            })
        if dataset == "MovieLens-1M":
            write_row_membership(staged / MEMBERSHIP_FILENAME, edges, disjoint)
        staged.replace(destination)
    print(f"Prepared and validated {dataset}: {destination}", flush=True)


def refresh_catalog(root):
    rows = []
    for dataset, source in SOURCES.items():
        for protocol in PROTOCOLS:
            path = root / "splits" / source["slug"] / protocol
            if not path.is_dir():
                continue
            manifest = read_json(path / "split_manifest.json")
            row = {"dataset": dataset, "protocol": protocol, "split_id": manifest["split_id"],
                   "outer_split_id": manifest["outer_split_id"], "split_dir": path.relative_to(root).as_posix()}
            rows.append(row)
    if not rows:
        raise ValueError("Prepare benchmark splits before exporting a split catalog")
    catalog_path = root / "split_catalog.csv"
    write_csv(catalog_path, rows)
    return read_split_catalog(catalog_path, root)


def run_plan(entries):
    for entry in entries.values():
        dataset, protocol = entry["dataset"], entry["protocol"]
        slug = SOURCES[dataset]["slug"]
        for repeat_id in range(1, REPEATS + 1):
            for variant in VARIANTS:
                yield {
                    "dataset": dataset, "protocol": protocol, "variant": variant, "repeat_id": repeat_id,
                    "split_id": entry["split_id"], "split_dir": entry["split_dir"],
                    "config_file": f"configs/{slug}.yaml",
                    "run_dir": f"runs/{slug}/{protocol}/{variant}/repeat_{repeat_id:02d}",
                    "seed_model": 41 + repeat_id, "seed_forest": 22 + repeat_id, "seed_svd": 18 + repeat_id,
                }


def evidence_names(protocol):
    subset = "train" if protocol == "shared" else "supervision"
    return ("run_metrics.json", "config_resolved.json", "input_manifest.json", "training_history.csv",
            f"predictions_{subset}.csv", "predictions_val.csv", "predictions_test.csv")


def train_one(root, row, device):
    from threadpoolctl import threadpool_limits
    from src.training import train

    output = root / row["run_dir"]
    if (output / "run_metrics.json").is_file():
        if not all((output / name).is_file() for name in evidence_names(row["protocol"])):
            raise FileExistsError(f"Incomplete run in {output}. Move that directory before retrying.")
        print(f"Already present: {output}", flush=True)
        return
    config = load_config(row["config_file"], {
        "variant": row["variant"], "device": device, "split_dir": str(root / row["split_dir"]),
        "output_dir": str(output), "configuration_status": "appendix_c6_new_reference_runs_v1",
        **{key: row[key] for key in ("seed_model", "seed_forest", "seed_svd")},
    })
    print(f"Training {row['dataset']} {row['protocol']} {row['variant']} repetition {row['repeat_id']}", flush=True)
    with threadpool_limits(limits=config["threads"]):
        train(config)


def score_predictions(predictions, edges, threshold):
    from src.metrics import evaluate

    signs, scores = [], []
    with predictions.open(newline="", encoding="utf-8") as seen, edges.open(newline="", encoding="utf-8") as expected:
        for row, edge in zip_longest(csv.DictReader(seen), csv.DictReader(expected)):
            if row is None or edge is None:
                raise ValueError(f"Prediction count differs from the fixed split: {predictions}")
            expected_edge = (edge["user"], edge["item"], int(edge["sign"]))
            if (row["user"], row["item"], int(row["true_sign"])) != expected_edge:
                raise ValueError(f"Prediction endpoints or signs differ from the fixed split: {predictions}")
            probability = float(row["positive_score"])
            predicted = int(row["predicted_sign"])
            if not isfinite(probability) or not 0 <= probability <= 1 or predicted != (1 if probability >= threshold else -1):
                raise ValueError(f"Invalid score or thresholded sign: {predictions}")
            signs.append(expected_edge[2])
            scores.append(probability)
    return evaluate(np.asarray(signs), np.asarray(scores), threshold)


def verified_run(root, row, entry):
    directory = root / row["run_dir"]
    log_path = directory / "run_metrics.json"
    log = read_json(log_path)
    config = read_json(directory / "config_resolved.json")
    input_info = read_json(directory / "input_manifest.json")
    seed_keys = ("seed_model", "seed_forest", "seed_svd")
    identity = ("dataset", "protocol", "variant")
    if any(log[key] != row[key] for key in identity) or log["seeds"] != {key: row[key] for key in seed_keys}:
        raise ValueError(f"Run identity/seed mismatch: {log_path}")
    if any(info != entry["files"] for info in (log["split_files"], input_info["files"])) or log["config"] != config:
        raise ValueError(f"Run configuration or split checksums disagree: {log_path}")
    if log["method"] != "SBED" or log.get("status", "ok") != "ok" or config["samples"] != 400:
        raise ValueError(f"Unexpected method, status, or sampling budget: {log_path}")
    if config["threshold_mode"] != "fixed" or log["selected_threshold"] != 0.5:
        raise ValueError(f"Unexpected threshold for the C.6 recipe: {log_path}")
    fields = {key: row[key] for key in (*identity, "repeat_id", "split_id", "run_dir", *seed_keys)}
    fields.update({"outer_split_id": entry["outer_split_id"], "best_epoch": log["best_epoch"],
                   "evidence_type": "validated_new_reference_run"})
    split_dir = root / row["split_dir"]
    training_subset = "supervision" if row["protocol"] == "disjoint" else "train"
    for subset in (training_subset, "val", "test"):
        predictions = directory / f"predictions_{subset}.csv"
        measured = score_predictions(predictions, split_dir / f"{subset}.csv", log["selected_threshold"])
        for metric in ("auc", "macro_f1"):
            if not isclose(measured[metric], log["metrics"][subset][metric], rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Logged {metric} differs from metric recomputed from {predictions}")
        fields[f"{subset}_predictions_sha256"] = sha256(predictions)
        if subset == "test":
            fields.update({"test_roc_auc": measured["auc"], "test_macro_f1": measured["macro_f1"]})
    fields["config_sha256"] = sha256(directory / "config_resolved.json")
    fields["run_metrics_sha256"] = sha256(log_path)
    return fields


def table_rows(records):
    from scipy.stats import t

    by_run = {(r["dataset"], r["protocol"], r["variant"], r["repeat_id"]): r for r in records}
    ids = range(1, REPEATS + 1)
    for dataset in SOURCES:
        for protocol in PROTOCOLS:
            keys = [(dataset, protocol, variant, index) for variant in VARIANTS for index in ids]
            if any(key not in by_run for key in keys):
                continue
            for metric, label in (("test_roc_auc", "ROC-AUC"), ("test_macro_f1", "Macro-F1")):
                full = np.array([by_run[dataset, protocol, "full", index][metric] for index in ids])
                no_ec = np.array([by_run[dataset, protocol, "no_ec", index][metric] for index in ids])
                difference = full - no_ec
                half = t.ppf(0.975, REPEATS - 1) * difference.std(ddof=1) / np.sqrt(REPEATS)
                yield {"dataset": dataset, "protocol": protocol, "metric": label, "n_paired_runs": REPEATS,
                       "full_mean": full.mean(), "full_sd": full.std(ddof=1),
                       "no_ec_mean": no_ec.mean(), "no_ec_sd": no_ec.std(ddof=1),
                       "delta_full_minus_no_ec": difference.mean(),
                       "delta_ci95_low": difference.mean() - half, "delta_ci95_high": difference.mean() + half}


def archive_review_evidence(root, output, entries, records):
    """Copy audited Review records from the public, anonymized benchmark."""
    review = output / "c6_review"
    for entry in entries.values():
        if entry["dataset"] != "Review":
            continue
        location = entry["split_dir"]
        destination = review / location
        destination.mkdir(parents=True, exist_ok=True)
        for filename in (*entry["files"], "split_manifest.json"):
            shutil.copyfile(root / location / filename, destination / filename)
    for record in records:
        if record["dataset"] != "Review":
            continue
        location = record["run_dir"]
        destination = review / location
        destination.mkdir(parents=True, exist_ok=True)
        for filename in evidence_names(record["protocol"]):
            shutil.copyfile(root / location / filename, destination / filename)


def publish(root, output):
    entries = refresh_catalog(root)
    splits = disjoint_manifest_rows(entries)
    membership = root / "splits" / SOURCES["MovieLens-1M"]["slug"] / MEMBERSHIP_FILENAME
    for row in splits:
        source = SOURCES[row["dataset"]]
        public_directory = (f"reproducibility/c6_review/{row['split_dir']}" if row["dataset"] == "Review" else "")
        row.update({"source_url": source["source_url"], "source_sha256": source["sha256"],
                    "data_origin": ORIGIN, "file_scope": "relative_to_local_archive_after_prepare",
                    "public_review_split_dir": public_directory, "movie_lens_membership_file": "",
                    "movie_lens_membership_sha256": ""})
        if row["dataset"] == "MovieLens-1M":
            row.update({"movie_lens_membership_file": f"reproducibility/{MEMBERSHIP_FILENAME}",
                        "movie_lens_membership_sha256": sha256(membership)})
    plan = list(run_plan(entries))
    records, configs, pending = [], [], []
    for row in plan:
        directory = root / row["run_dir"]
        log = directory / "run_metrics.json"
        if not all((directory / name).is_file() for name in evidence_names(row["protocol"])):
            pending.append(row["run_dir"])
            continue
        entry = entries[row["dataset"], row["protocol"], row["split_id"]]
        record = verified_run(root, row, entry)
        config = read_json(directory / "config_resolved.json")
        config.update({"split_dir": row["split_dir"], "output_dir": row["run_dir"]})
        run = read_json(log)
        records.append(record)
        configs.append({"run_dir": row["run_dir"], "configuration": config, "software": run["environment"]})

    executed_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    output.mkdir(exist_ok=True, parents=True)
    # A new export starts from an empty directory, so a partial rerun cannot inherit old tables.
    if any(output.iterdir()):
        raise FileExistsError(f"Use an empty public export directory: {output}")
    shutil.copyfile(root / "split_catalog.csv", output / "split_catalog.csv")
    if membership.is_file():
        shutil.copyfile(membership, output / MEMBERSHIP_FILENAME)
    write_csv(output / "disjoint_split_manifest.csv", splits)
    write_csv(output / "c6_run_plan.csv", plan)
    if records:
        fields = list(dict.fromkeys(key for row in records for key in row))
        write_csv(output / "c6_per_run_metrics.csv", records, fields)
        write_json(output / "c6_run_configurations.json", configs)
    table = list(table_rows(records))
    if table:
        write_csv(output / "table_c5_new_reference.csv", table)
    archive_review_evidence(root, output, entries, records)
    write_json(output / "c6_release_status.json", {
        "result_scope": "Appendix C.6 only. New splits and reference runs.",
        "implementation_reference_commit": BASE_COMMIT,
        "executed_commit": executed_commit,
        "c6_script_sha256": sha256(Path(__file__)),
        "verified_disjoint_splits": len(splits), "validated_runs": len(records),
        "required_runs": len(SOURCES) * len(PROTOCOLS) * len(VARIANTS) * REPEATS,
        "datasets_prepared": list(dict.fromkeys(row["dataset"] for row in splits)),
        "table_dataset_protocols": sorted({f"{row['dataset']}:{row['protocol']}" for row in table}),
        "pending_run_dirs": pending, "export_software": versions(),
    })
    print(f"Exported {len(splits)} disjoint split manifests, {len(records)} verified runs and {len(table)} summary rows", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "train", "publish"))
    parser.add_argument("--archive", type=Path, default=Path("outputs/c6_reference"))
    parser.add_argument("--dataset", choices=("all", *SOURCES), default="all")
    parser.add_argument("--source-dir", type=Path, help="Directory for official source files")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", type=Path, help="Empty public export directory for publish")
    args = parser.parse_args()
    root = args.archive.resolve()
    datasets = tuple(SOURCES) if args.dataset == "all" else (args.dataset,)
    if args.jobs < 1 or (args.jobs != 1 and args.device.startswith("cuda")):
        parser.error("Use at least one job and one job per CUDA run group")
    if args.command == "prepare":
        sources = args.source_dir or root / "sources"
        for dataset in datasets:
            prepare_dataset(dataset, root, sources)
        refresh_catalog(root)
    elif args.command == "train":
        rows = [row for row in run_plan(refresh_catalog(root)) if row["dataset"] in datasets]
        if set(datasets) != {row["dataset"] for row in rows}:
            parser.error("Prepare the selected datasets before training")
        if args.jobs == 1:
            for row in rows:
                train_one(root, row, args.device)
        else:
            with ProcessPoolExecutor(args.jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
                for future in [pool.submit(train_one, root, row, args.device) for row in rows]:
                    future.result()
    else:
        if args.out is None:
            parser.error("Provide --out for the public export")
        publish(root, args.out)


if __name__ == "__main__":
    main()
