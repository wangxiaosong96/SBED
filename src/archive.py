"""Validate archived split and run provenance before exporting manuscript artifacts."""
from __future__ import annotations

import csv
from pathlib import Path

from .data import load_splits
from .io import read_json, sha256


DATASETS = ("Review", "Senate", "Bonanza", "House1to10", "MovieLens-1M", "Amazon-Book")
OUTER_SPLITS = ("train", "val", "test")
C8_DATASETS = ("MovieLens-1M", "Amazon-Book")
C8_METHODS = ("DiSign", "LightGCL", "SigFJProp", "SIGformer", "SBED")


def catalog_rows(path, required):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        missing = set(required) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path}: missing columns {', '.join(sorted(missing))}")
        rows = []
        for line, row in enumerate(reader, start=2):
            if None in row or any(not (row[key] or "").strip() for key in required):
                raise ValueError(f"{path}:{line}: provide values for {', '.join(required)}")
            rows.append({key: (value or "").strip() for key, value in row.items()})
    if not rows:
        raise ValueError(f"{path}: the catalog has a header and needs archived records")
    return rows


def archive_path(root, relative):
    path = Path(relative)
    if path.is_absolute():
        raise ValueError(f"Use a path relative to the archive root: {relative}")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"Path leaves the archive root: {relative}")
    return resolved


def _seed(value, source):
    if value is None or value == "":
        return ""
    try:
        seed = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{source}: invalid seed {value!r}") from error
    if isinstance(value, bool) or (isinstance(value, float) and int(value) != value) or seed < 0:
        raise ValueError(f"{source}: invalid seed {value!r}")
    return seed


def _split_field(row, manifest, field):
    explicit, archived = row.get(field, ""), manifest.get(field, "")
    if explicit != "" and archived not in ("", None) and str(explicit) != str(archived):
        raise ValueError(f"{row['split_dir']}: catalog and manifest disagree on {field}")
    return explicit if explicit != "" else archived


def read_split_catalog(path, root):
    root = Path(root).resolve()
    entries = {}
    for row in catalog_rows(path, ("dataset", "protocol", "split_id", "split_dir")):
        dataset, protocol, split_id = row["dataset"], row["protocol"], row["split_id"]
        identity = (dataset, protocol, split_id)
        if dataset not in DATASETS or protocol not in {"shared", "disjoint"}:
            raise ValueError(f"Expected a manuscript dataset and shared/disjoint protocol: {identity}")
        if identity in entries:
            raise ValueError(f"Duplicate archived split: {identity}")
        directory = archive_path(root, row["split_dir"])
        splits, _, mapping, info = load_splits(directory)
        manifest = info["split_manifest"] or {}
        origin = str(manifest.get("data_origin", "")) + " " + str(manifest.get("source_path", ""))
        if directory.is_relative_to(root / "data/demo") or "synthetic" in origin.lower():
            raise ValueError(f"Demo/synthetic edge files are outside the manuscript archive: {row['split_dir']}")
        if info["protocol"] != protocol:
            raise ValueError(f"Fixed files do not match protocol {protocol}: {row['split_dir']}")
        if manifest.get("split_id") is not None and str(manifest["split_id"]) != split_id:
            raise ValueError(f"{row['split_dir']}: split ID differs from its manifest")
        fields = {
            key: _seed(_split_field(row, manifest, key), row["split_dir"])
            for key in ("split_seed", "outer_split_seed", "context_split_seed")
        }
        counts = {}
        for name, edges in splits.items():
            positive = sum(edge.sign == 1 for edge in edges)
            counts[name] = (len(edges), positive, len(edges) - positive)
        entries[identity] = {
            "dataset": dataset, "protocol": protocol, "split_id": split_id,
            "outer_split_id": row.get("outer_split_id", ""),
            "split_dir": directory.relative_to(root).as_posix(), **fields,
            "requested_context_fraction": _split_field(row, manifest, "requested_context_fraction"),
            "n_users": len(mapping["users"]), "n_items": len(mapping["items"]),
            "counts": counts, "coverage": info["coverage"], "files": info["files"],
        }

    for identity, entry in entries.items():
        outer_id = entry["outer_split_id"]
        if entry["protocol"] == "disjoint" and outer_id:
            reference_key = (entry["dataset"], "shared", outer_id)
            if reference_key not in entries:
                raise ValueError(f"{identity}: no archived shared split for outer_split_id {outer_id}")
            outer = entries[reference_key]
            if any(entry["files"][f"{name}.csv"] != outer["files"][f"{name}.csv"] for name in OUTER_SPLITS):
                raise ValueError(f"{identity}: outer train/val/test checksums differ from {outer_id}")
            reference_seed = outer["outer_split_seed"] if outer["outer_split_seed"] != "" else outer["split_seed"]
            if entry["outer_split_seed"] == "":
                entry["outer_split_seed"] = reference_seed
            elif reference_seed != "" and entry["outer_split_seed"] != reference_seed:
                raise ValueError(f"{identity}: outer split seed differs from {outer_id}")
    return entries


def disjoint_manifest_rows(entries):
    rows = []
    for entry in entries.values():
        if entry["protocol"] != "disjoint":
            continue
        row = {k: v for k, v in entry.items() if k not in {"counts", "coverage", "files"}}
        context = entry["counts"]["context"][0]
        supervision = entry["counts"]["supervision"][0]
        row["realized_context_fraction"] = context / (context + supervision)
        row["realized_context_to_supervision_ratio"] = context / supervision
        for name, (total, positive, negative) in entry["counts"].items():
            filename = f"{name}.csv"
            row.update({
                f"n_{name}": total, f"n_{name}_positive": positive, f"n_{name}_negative": negative,
                f"{name}_file": f"{entry['split_dir']}/{filename}",
                f"{name}_sha256": entry["files"][filename],
            })
        for name, counts in entry["coverage"].items():
            row[f"{name}_missing_users"] = counts["missing_users"]
            row[f"{name}_missing_items"] = counts["missing_items"]
        rows.append(row)
    return rows


def read_run_catalog(path, root, splits):
    root = Path(root).resolve()
    runs, seen, used_logs = [], set(), set()
    for row in catalog_rows(path, ("dataset", "method", "variant", "protocol", "repeat_id", "split_id", "run_log_path")):
        dataset, protocol, split_id = row["dataset"], row["protocol"], row["split_id"]
        split_key = (dataset, protocol, split_id)
        if split_key not in splits:
            raise ValueError(f"Run references an unknown split: {split_key}")
        key = (dataset, row["method"], row["variant"], protocol, row["repeat_id"])
        log_path = archive_path(root, row["run_log_path"])
        if key in seen or log_path in used_logs:
            raise ValueError(f"Duplicate run identity or log: {key} at {log_path}")
        seen.add(key)
        used_logs.add(log_path)
        log = read_json(log_path)
        method = log.get("method", "SBED" if "implementation_version" in log else None)
        if (log.get("dataset"), method, log.get("variant"), log.get("protocol")) != key[:4]:
            raise ValueError(f"{log_path}: dataset, method, variant, or protocol differs from the catalog")
        split = splits[split_key]
        if log.get("split_files") != split["files"]:
            raise ValueError(f"{log_path}: the logged split hashes differ from the archived edge files")
        seeds = log.get("seeds", {})
        model_seed = _seed(seeds.get("seed_model"), log_path)
        if model_seed == "":
            raise ValueError(f"{log_path}: no recorded model seed")
        if not isinstance(log.get("config"), dict) or not log["config"]:
            raise ValueError(f"{log_path}: no resolved run configuration")
        if log.get("status", "ok") not in {"ok", "oom", "error"}:
            raise ValueError(f"{log_path}: status must be ok, oom, or error")
        status = log.get("status", "ok")
        if status == "ok" and not all(k in log.get("metrics", {}).get("test", {}) for k in ("auc", "macro_f1")):
            raise ValueError(f"{log_path}: missing ROC-AUC or Macro-F1 from the held-out test results")
        flag = row.get("include_c8", "")
        if flag not in {"", "0", "1"}:
            raise ValueError(f"{log_path}: include_c8 must be 0 or 1")
        runs.append({
            **row, "run_log_path": log_path.relative_to(root).as_posix(), "log_sha256": sha256(log_path),
            "run_seed": model_seed, "status": status, "include_c8": flag == "1",
            "split": split, "log": log,
        })
    return runs
