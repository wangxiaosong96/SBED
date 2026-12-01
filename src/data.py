"""Explicit CSV inputs, fixed splits, separate node namespaces, and coverage checks."""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import csv
import numpy as np
from .io import sha256, read_json, write_json, write_csv


@dataclass(frozen=True)
class Edge:
    user: str
    item: str
    sign: int


def read_edges(path, conflict_policy="error", rating_column=None, positive_min=4.0,
               exclude_ratings=(), user_column="user", item_column="item", sign_column="sign"):
    if conflict_policy not in {"error", "drop"}:
        raise ValueError("conflict_policy must be error or drop")
    pairs, conflicted = {}, set()
    stats = {"input_rows": 0, "exact_duplicates": 0, "excluded_ratings": 0, "conflicting_pairs": 0}
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        needed = {user_column, item_column, rating_column or sign_column}
        if not needed.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: expected CSV columns {sorted(needed)}")
        for line, row in enumerate(reader, 2):
            stats["input_rows"] += 1
            u, i = row[user_column].strip(), row[item_column].strip()
            if not u or not i:
                raise ValueError(f"{path}:{line}: empty endpoint")
            if rating_column:
                rating = float(row[rating_column])
                if not np.isfinite(rating):
                    raise ValueError(f"{path}:{line}: non-finite rating")
                if rating in exclude_ratings:
                    stats["excluded_ratings"] += 1
                    continue
                sign = 1 if rating >= positive_min else -1
            else:
                value = float(row[sign_column])
                if value not in {-1.0, 1.0}:
                    raise ValueError(f"{path}:{line}: signed labels must be -1 or +1")
                sign = int(value)
            pair = (u, i)
            if pair in conflicted:
                continue
            if pair in pairs:
                if pairs[pair].sign == sign:
                    stats["exact_duplicates"] += 1
                else:
                    if conflict_policy == "error":
                        raise ValueError(f"Conflicting labels for {pair}; resolve explicitly or use --conflicts drop")
                    del pairs[pair]
                    conflicted.add(pair)
            else:
                pairs[pair] = Edge(u, i, sign)
    stats["conflicting_pairs"] = len(conflicted)
    edges = list(pairs.values())
    stats["retained_pairs"] = len(edges)
    if not edges:
        raise ValueError(f"{path}: no retained signed interactions")
    return edges, stats


def save_edges(path, edges):
    write_csv(path, ({"user": e.user, "item": e.item, "sign": e.sign} for e in edges), ["user", "item", "sign"])


def coverage_reserve(edges, rng):
    """Randomized edge cover without consulting edge signs."""
    users, items, reserve = set(), set(), set()
    for idx in rng.permutation(len(edges)):
        edge = edges[int(idx)]
        if edge.user not in users or edge.item not in items:
            reserve.add(int(idx))
            users.add(edge.user)
            items.add(edge.item)
    return reserve


def fixed_split(edges, seed=17, val_fraction=0.1, test_fraction=0.1,
                protocol="shared", context_fraction=0.8):
    if not (0 < val_fraction < 1 and 0 < test_fraction < 1 and val_fraction + test_fraction < 1):
        raise ValueError("Require positive validation/test fractions whose sum is below one")
    if protocol not in {"shared", "disjoint"}:
        raise ValueError("protocol must be shared or disjoint")
    rng = np.random.default_rng(seed)
    reserve = coverage_reserve(edges, rng)
    val_ids, test_ids = set(), set()
    for sign in (-1, 1):
        ids = [j for j, e in enumerate(edges) if e.sign == sign]
        if len(ids) < 3:
            raise ValueError("Each class requires at least three interactions")
        nv = max(1, int(round(len(ids) * val_fraction)))
        nt = max(1, int(round(len(ids) * test_fraction)))
        available = rng.permutation([j for j in ids if j not in reserve]).tolist()
        if len(available) < nv + nt:
            raise ValueError("Coverage reservation leaves too few holdout edges in a class; reduce holdout fractions")
        val_ids.update(available[:nv])
        test_ids.update(available[nv:nv + nt])
    train = [e for j, e in enumerate(edges) if j not in val_ids | test_ids]
    result = {"train": train, "val": [edges[j] for j in sorted(val_ids)],
              "test": [edges[j] for j in sorted(test_ids)]}
    if protocol == "disjoint":
        if not 0 < context_fraction < 1:
            raise ValueError("context_fraction must be between zero and one")
        context_ids = coverage_reserve(train, rng)
        target = int(round(context_fraction * len(train)))
        if target < len(context_ids) or target >= len(train):
            raise ValueError("Requested context fraction cannot meet endpoint coverage and leave supervision edges")
        remaining = rng.permutation([j for j in range(len(train)) if j not in context_ids]).tolist()
        context_ids.update(remaining[:target - len(context_ids)])
        result["context"] = [e for j, e in enumerate(train) if j in context_ids]
        result["supervision"] = [e for j, e in enumerate(train) if j not in context_ids]
        if len({e.sign for e in result["supervision"]}) != 2:
            raise ValueError("Supervision has only one class; change context fraction or split seed")
    return result, {"algorithm": "randomized-coverage-reserve-then-class-stratified-holdout",
                    "split_seed": seed, "reserved_training_edges": len(reserve), "protocol": protocol,
                    "requested_val_fraction": val_fraction, "requested_test_fraction": test_fraction,
                    "requested_context_fraction": context_fraction if protocol == "disjoint" else None}


def validate_splits(splits):
    def pairs(es):
        return {(e.user, e.item) for e in es}
    def endpoint_sets(es):
        return {e.user for e in es}, {e.item for e in es}
    for name, es in splits.items():
        if not es:
            raise ValueError(f"Empty split: {name}")
        if len(pairs(es)) != len(es):
            raise ValueError(f"Duplicate pair within {name}")
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if pairs(splits[a]) & pairs(splits[b]):
            raise ValueError(f"Pair overlap between {a} and {b}")
    has_context, has_sup = "context" in splits, "supervision" in splits
    if has_context != has_sup:
        raise ValueError("Both context.csv and supervision.csv must be provided")
    if has_context:
        if pairs(splits["context"]) & pairs(splits["supervision"]):
            raise ValueError("Structural context and supervision overlap")
        if pairs(splits["context"]) | pairs(splits["supervision"]) != pairs(splits["train"]):
            raise ValueError("Context and supervision must partition train")
        train_labels = {(e.user, e.item): e.sign for e in splits["train"]}
        for name in ("context", "supervision"):
            if any(train_labels[(e.user, e.item)] != e.sign for e in splits[name]):
                raise ValueError("Context/supervision labels disagree with train.csv")
    context = splits.get("context", splits["train"])
    cu, ci = endpoint_sets(context)
    coverage = {}
    for name in ("train", "val", "test", "supervision"):
        if name not in splits:
            continue
        u, i = endpoint_sets(splits[name])
        missing_u, missing_i = u - cu, i - ci
        coverage[name] = {"missing_users": len(missing_u), "missing_items": len(missing_i)}
        if missing_u or missing_i:
            raise ValueError(f"{name} endpoints absent from structural context: {coverage[name]}")
    for name in ("val", "test", "supervision" if has_sup else "train"):
        if {e.sign for e in splits[name]} != {-1, 1}:
            raise ValueError(f"{name} needs both classes for this evaluation protocol")
    return coverage


def prepare(input_path, out_dir, **kwargs):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("*.csv")):
        raise FileExistsError("Output already contains CSV files; use a fresh split directory")
    options = {k: kwargs.pop(k) for k in list(kwargs) if k in {
        "conflict_policy", "rating_column", "positive_min", "exclude_ratings", "user_column", "item_column", "sign_column"}}
    edges, filtering = read_edges(input_path, **options)
    splits, manifest = fixed_split(edges, **kwargs)
    coverage = validate_splits(splits)
    for name, es in splits.items():
        save_edges(out / f"{name}.csv", es)
    manifest.update({"source_path": str(input_path), "source_sha256": sha256(input_path),
                     "filtering": filtering, "parsing_options": options, "coverage": coverage,
                     "counts": {name: {"total": len(es), "positive": sum(e.sign == 1 for e in es),
                                       "negative": sum(e.sign == -1 for e in es)} for name, es in splits.items()},
                     "files": {f"{name}.csv": sha256(out / f"{name}.csv") for name in splits}})
    write_json(out / "split_manifest.json", manifest)
    return manifest


def load_splits(directory):
    path = Path(directory)
    splits = {}
    for name in ("train", "val", "test", "context", "supervision"):
        f = path / f"{name}.csv"
        if f.exists():
            es, stats = read_edges(f)
            if stats["exact_duplicates"]:
                raise ValueError(f"Fixed split {f} contains duplicates; resolve and archive explicitly")
            splits[name] = es
    if not {"train", "val", "test"}.issubset(splits):
        raise FileNotFoundError(f"{path}: need train.csv, val.csv, test.csv; see 'sbed prepare --help'")
    coverage = validate_splits(splits)
    hashes = {f"{name}.csv": sha256(path / f"{name}.csv") for name in splits}
    manifest_path = path / "split_manifest.json"
    source_manifest = read_json(manifest_path) if manifest_path.exists() else None
    if source_manifest is not None:
        expected = source_manifest.get("files", {})
        for name, h in expected.items():
            if hashes.get(name) != h:
                raise ValueError(f"Fixed split checksum mismatch: {name}; do not overwrite archived splits")
    all_edges = splits["train"] + splits["val"] + splits["test"]
    users, items = sorted({e.user for e in all_edges}), sorted({e.item for e in all_edges})
    mapping = {"users": users, "items": items, "item_global_offset": len(users)}
    umap, imap = {u: j for j, u in enumerate(users)}, {i: j for j, i in enumerate(items)}
    encoded = {name: np.asarray([(umap[e.user], imap[e.item], e.sign) for e in es], dtype=np.int64)
               for name, es in splits.items()}
    return splits, encoded, mapping, {"files": hashes, "coverage": coverage,
        "protocol": "disjoint" if "context" in splits else "shared", "split_manifest": source_manifest}
