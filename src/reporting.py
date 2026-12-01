"""Regenerate summary tables and paired intervals from actual archived runs."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import t as student_t, ttest_1samp
from .io import read_json, write_csv, write_json


def summarize(run_root, out_dir, reference="full"):
    records = []
    for path in sorted(Path(run_root).rglob("run_metrics.json")):
        r = read_json(path)
        records.append((path, r))
    if not records:
        raise ValueError("No run_metrics.json files found")
    rows, groups = [], {}
    for path, r in records:
        m = r["metrics"]["test"]
        row = {"dataset": r["dataset"], "variant": r["variant"], "protocol": r["protocol"],
               **r["seeds"], **{k: m[k] for k in ("auc", "macro_f1", "negative_ap", "negative_f1")},
               "best_epoch": r["best_epoch"], "total_seconds": r["timing"]["total_seconds"], "run_path": str(path.parent)}
        rows.append(row)
        key = (r["dataset"], r["variant"], r["protocol"])
        groups.setdefault(key, []).append(r)
    means = []
    for (dataset, variant, protocol), runs in groups.items():
        excluded = {"seed_model", "seed_forest", "seed_svd", "output_dir", "split_dir"}
        signatures = {json.dumps({k: v for k, v in r["config"].items() if k not in excluded}, sort_keys=True)
                      for r in runs}
        if len(signatures) > 1:
            raise ValueError(f"Mixed hyperparameter configurations for {dataset}/{variant}/{protocol}; summarize separately")
        for metric in ("auc", "macro_f1", "negative_ap", "negative_f1"):
            values = np.asarray([r["metrics"]["test"][metric] for r in runs], dtype=float)
            means.append({"dataset": dataset, "variant": variant, "protocol": protocol, "metric": metric,
                          "n_runs": len(values), "mean": float(values.mean()),
                          "sd": float(values.std(ddof=1)) if len(values) > 1 else None})
    def pair_key(r):
        return json.dumps([r["split_files"], r["seeds"]], sort_keys=True)
    comparisons = []
    for (dataset, variant, protocol), runs in groups.items():
        if variant == reference:
            continue
        ref_runs = groups.get((dataset, reference, protocol), [])
        ref = {}
        for r in ref_runs:
            key = pair_key(r)
            if key in ref:
                raise ValueError("Duplicate reference pairing key; remove duplicate archived runs from summary input")
            ref[key] = r
        seen, matched = set(), []
        for r in runs:
            key = pair_key(r)
            if key in seen:
                raise ValueError("Duplicate comparator pairing key")
            seen.add(key)
            if key in ref:
                matched.append((ref[key], r))
        for metric in ("auc", "macro_f1", "negative_ap"):
            if not matched:
                continue
            delta = np.asarray([a["metrics"]["test"][metric] - b["metrics"]["test"][metric] for a, b in matched])
            n = len(delta)
            sd = float(delta.std(ddof=1)) if n > 1 else None
            margin = float(student_t.ppf(.975, n - 1) * sd / np.sqrt(n)) if n > 1 else None
            if n < 2:
                p = None
            elif sd == 0:
                p = 1.0 if np.all(delta == 0) else 0.0
            else:
                p = float(ttest_1samp(delta, 0).pvalue)
            comparisons.append({"dataset": dataset, "protocol": protocol, "reference": reference,
                                "comparator": variant, "metric": metric, "n_paired": n,
                                "mean_difference": float(delta.mean()),
                                "ci95_low": float(delta.mean() - margin) if margin is not None else None,
                                "ci95_high": float(delta.mean() + margin) if margin is not None else None,
                                "paired_t_p": p, "holm_p": None})
    valid = sorted([r for r in comparisons if r["paired_t_p"] is not None], key=lambda r: r["paired_t_p"])
    previous = 0.0
    for j, row in enumerate(valid):
        previous = max(previous, min(1.0, (len(valid) - j) * row["paired_t_p"]))
        row["holm_p"] = previous
    out = Path(out_dir)
    write_csv(out / "per_run.csv", rows)
    write_csv(out / "summary_mean_sd.csv", means)
    write_csv(out / "paired_comparisons.csv", comparisons, fields=["dataset", "protocol", "reference", "comparator", "metric", "n_paired", "mean_difference", "ci95_low", "ci95_high", "paired_t_p", "holm_p"])
    write_json(out / "summary_notes.json", {
        "n_run_files": len(records), "n_tests_in_holm_family": len(valid),
        "pairing": "identical fixed-split checksums and seed manifests",
        "uncertainty": "paired Student-t intervals across runs; fixed-split seed repeats do not quantify across-split uncertainty",
        "multiplicity": "Holm correction over all paired comparisons present in this summary invocation",
        "constant_differences": "zero empirical variance gives a degenerate t interval; this is not proof of zero population uncertainty"})
