"""Fixed-context Monte Carlo audit for Figure 6 and Table C7."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.linalg import solve
from scipy.stats import t as student_t

from .data import load_splits
from .forest import sample_equilibrium_prefixes, signed_adjacency
from .io import read_json, versions, write_csv, write_json


AUDIT_SCHEMA_VERSION = 2
NEIGHBOR_ZERO_TOLERANCE = 1e-12
TABLE_C7_BUDGET = 400


def exact_equilibrium(adjacency):
    a = adjacency.toarray()
    degree = abs(a).sum(axis=1)
    identity = np.eye(len(a))
    signed_system = identity + np.diag(degree) - a
    unsigned_system = identity + np.diag(degree) - abs(a)
    q = solve(signed_system, identity, assume_a="pos")
    r = solve(unsigned_system, identity, assume_a="pos")
    return q, r, float(np.linalg.norm(signed_system @ q - identity, ord="fro"))


def off_diagonal(matrix):
    result = np.array(matrix, dtype=np.float64, copy=True)
    np.fill_diagonal(result, 0)
    return result


def exact_sets(matrix, n_users, k_cross, k_same):
    """Rank nonzero neighbors by magnitude, then by original node index."""
    matrix = sparse.csr_matrix(matrix)
    n_items = matrix.shape[0] - n_users
    neighborhoods = {"cross": [], "same": []}
    gaps = {"cross": [], "same": []}
    for row in range(matrix.shape[0]):
        begin, end = matrix.indptr[row:row + 2]
        cols = matrix.indices[begin:end]
        magnitudes = abs(matrix.data[begin:end])
        is_neighbor = (cols != row) & (magnitudes > NEIGHBOR_ZERO_TOLERANCE)
        is_cross = (cols < n_users) != (row < n_users)
        cross_candidates, same_candidates = (
            (n_items, n_users - 1) if row < n_users else (n_users, n_items - 1)
        )
        channels = (
            ("cross", k_cross, is_cross, cross_candidates),
            ("same", k_same, ~is_cross, same_candidates),
        )
        for channel, budget, channel_mask, population in channels:
            mask = is_neighbor & channel_mask
            ids, weights = cols[mask], magnitudes[mask]
            order = np.lexsort((ids, -weights))
            neighborhoods[channel].append(set(ids[order[:budget]]))
            if 0 < budget < population:
                # Missing ranked coefficients have magnitude zero.
                kth = weights[order[budget - 1]] if len(order) >= budget else 0.0
                next_k = weights[order[budget]] if len(order) > budget else 0.0
                gaps[channel].append(float(kth - next_k))
    return neighborhoods, gaps


def _overlap(exact, estimated):
    values = [len(reference & candidate) / len(reference)
              for reference, candidate in zip(exact, estimated) if reference]
    return float(np.mean(values)) if values else None


def _mean_interval(group, key, t_factor):
    if group[0][key] is None:
        return None, None, None
    values = np.asarray([row[key] for row in group], dtype=float)
    mean = float(values.mean())
    half_width = float(t_factor * values.std(ddof=1))
    return mean, mean - half_width, mean + half_width


def _quantiles(values):
    if not len(values):
        return None
    return dict(zip(["min", "q05", "median", "q95", "max"],
                    np.quantile(values, [0, .05, .5, .95, 1]).tolist()))


def audit(split_dir, out_dir, samples=(50, 100, 200, 400, 800), repeats=20, seed=100,
          k_cross=16, k_same=16, max_exact_nodes=2500, dataset=None):
    samples = tuple(samples)
    if not samples or any(int(size) != size or size < 1 for size in samples):
        raise ValueError("Sample budgets must be positive integers")
    if repeats < 2 or seed < 0 or min(k_cross, k_same) < 0:
        raise ValueError("Require at least two repetitions and nonnegative seed and Top-K budgets")
    budgets = sorted({int(size) for size in samples})
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Audit output is nonempty; use a fresh directory")

    _, encoded, mapping, split_info = load_splits(split_dir)
    n_users, n_items = len(mapping["users"]), len(mapping["items"])
    n_nodes = n_users + n_items
    if n_nodes > max_exact_nodes:
        raise ValueError("Exact dense audit exceeds max_exact_nodes; use a small graph or raise the explicit limit")
    context_key = "context" if "context" in encoded else "train"
    context = encoded[context_key]
    context_file = f"{context_key}.csv"
    manifest = split_info["split_manifest"] or {}
    split_id = manifest.get("split_id") or Path(split_dir).name
    dataset = dataset or split_id

    adjacency = signed_adjacency(context, n_users, n_items)
    q, unsigned_q, residual = exact_equilibrium(adjacency)
    off_q = off_diagonal(q)
    denominator_squared = float(np.square(off_q).sum())
    if denominator_squared <= 0:
        raise ValueError("Off-diagonal relative error is undefined for this graph")
    variance = unsigned_q - q * q
    np.fill_diagonal(variance, 0)
    if variance.min() < -1e-10:
        raise RuntimeError("Numerical inconsistency in exact variance computation")
    variance_sum = float(np.maximum(variance, 0).sum())
    offdiag_root_mass = float(n_nodes - np.trace(unsigned_q))
    identity_residual = denominator_squared + variance_sum - offdiag_root_mass
    if not np.isclose(denominator_squared + variance_sum, offdiag_root_mass, rtol=1e-10, atol=1e-10):
        raise RuntimeError("Exact audit failed the B_off + V_off = n - tr(unsigned_Q) check")
    coefficient_quantiles = _quantiles(abs(off_q[~np.eye(n_nodes, dtype=bool)]))
    del off_q, unsigned_q, variance
    target_sets, gaps = exact_sets(q, n_users, k_cross, k_same)
    rows_by_budget = {size: [] for size in budgets}

    for rep, sequence in enumerate(np.random.SeedSequence(seed).spawn(repeats)):
        forest_seed = int(sequence.generate_state(1, dtype=np.uint64)[0])
        for estimate, info in sample_equilibrium_prefixes(adjacency, budgets, forest_seed):
            sample_count = info["actual_samples"]
            # Absent coefficients are zero, and no Top-K is applied to this error.
            difference = estimate.toarray()
            difference -= q
            np.fill_diagonal(difference, 0)
            np.square(difference, out=difference)
            square_error = float(difference.sum())
            del difference
            relative_squared_error = square_error / denominator_squared
            estimated_sets, _ = exact_sets(estimate, n_users, k_cross, k_same)
            rows_by_budget[sample_count].append({
                "samples": sample_count, "repeat": rep, "forest_seed": forest_seed,
                "actual_samples": sample_count, "squared_frobenius_error_offdiag": square_error,
                "relative_squared_frobenius_error_offdiag": relative_squared_error,
                "relative_frobenius_error_offdiag": float(np.sqrt(relative_squared_error)),
                "cross_overlap": _overlap(target_sets["cross"], estimated_sets["cross"]),
                "same_overlap": _overlap(target_sets["same"], estimated_sets["same"]),
                "walk_steps": info["walk_steps"], "sampling_seconds": info["seconds"],
            })
        print(f"audit {dataset}: repetition {rep + 1}/{repeats} complete", flush=True)

    summary = []
    t_factor = float(student_t.ppf(0.975, repeats - 1) / np.sqrt(repeats))
    for sample_count, group in rows_by_budget.items():
        mse, mse_low, mse_high = _mean_interval(group, "squared_frobenius_error_offdiag", t_factor)
        mean, low, high = _mean_interval(group, "relative_squared_frobenius_error_offdiag", t_factor)
        theoretical_mse = variance_sum / sample_count
        theoretical_mean = theoretical_mse / denominator_squared
        root_errors = np.asarray([row["relative_frobenius_error_offdiag"] for row in group])
        row = {
            "samples": sample_count, "repeats": repeats,
            "mean_relative_squared_error": mean, "relative_squared_error_ci_low": low,
            "relative_squared_error_ci_high": high, "theoretical_relative_squared_error": theoretical_mean,
            "mean_squared_error_offdiag": mse, "mse_ci_low": mse_low, "mse_ci_high": mse_high,
            "theoretical_mse_offdiag": theoretical_mse,
            "mean_relative_error": float(root_errors.mean()),
            "std_relative_error": float(root_errors.std(ddof=1)),
            "rms_relative_error": float(np.sqrt(mean)),
            "theoretical_rms_relative_error": float(np.sqrt(theoretical_mean)),
        }
        for channel in ("cross", "same"):
            metric = f"{channel}_overlap"
            overlap, lower, upper = _mean_interval(group, metric, t_factor)
            row[f"mean_{metric}"] = overlap
            row[f"{metric}_ci_low"] = lower
            row[f"{metric}_ci_high"] = upper
        summary.append(row)
        print(f"audit S={sample_count}: relative squared error={mean:.6g} theory={theoretical_mean:.6g}",
              flush=True)

    report = {
        "audit_schema_version": AUDIT_SCHEMA_VERSION,
        "dataset": dataset, "audit_split_id": split_id,
        "result_status": "fresh_audit_not_published_figure_values",
        "split_files": split_info["files"], "protocol": split_info["protocol"],
        "context_file": context_file, "context_sha256": split_info["files"][context_file],
        "n_users": n_users, "n_items": n_items, "n_nodes": n_nodes, "n_context_edges": len(context),
        "base_seed": seed, "repetitions": repeats, "sample_budgets": budgets,
        "sampling_design": "one independent forest sequence per repetition; budgets use nested prefixes",
        "k_cross": k_cross, "k_same": k_same,
        "exact_solver_residual_frobenius": residual, "offdiagonal_denominator_squared": denominator_squared,
        "single_forest_offdiagonal_variance_sum": variance_sum,
        "offdiagonal_unsigned_root_mass": offdiag_root_mass, "variance_identity_residual": identity_residual,
        "coefficient_magnitude_quantiles": coefficient_quantiles,
        "boundary_gaps": {channel: _quantiles(values) for channel, values in gaps.items()},
        "eligible_nodes": {channel: sum(bool(neighbors) for neighbors in sets)
                           for channel, sets in target_sets.items()},
        "neighborhood_zero_tolerance": NEIGHBOR_ZERO_TOLERANCE,
        "overlap_definition": ("exclude self and numerical zeros; lower node index breaks ties; "
                               "divide by exact neighborhood size and average over nonempty exact neighborhoods"),
        "error_definition": ("off-diagonal squared Frobenius error of the raw unsparsified estimate, "
                             "divided by the squared off-diagonal Frobenius norm of exact Q"),
        "interval_definition": "two-sided 95% Student t interval across independent repetitions",
        "environment": versions(), "summary": summary,
    }
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "audit_per_repeat.csv", [row for group in rows_by_budget.values() for row in group])
    write_csv(out / "audit_summary.csv", summary)
    write_json(out / "audit_report.json", report)
    return report


def _table_c7_row(report, summary):
    return {
        "dataset": report["dataset"], "audit_split_id": report["audit_split_id"],
        "samples": summary["samples"], "repetitions": summary["repeats"],
        "n_nodes": report["n_nodes"], "n_context_edges": report["n_context_edges"],
        "B_off": report["offdiagonal_denominator_squared"],
        "V_off": report["single_forest_offdiagonal_variance_sum"],
        "theoretical_mean": summary["theoretical_relative_squared_error"],
        "empirical_mean": summary["mean_relative_squared_error"],
        "ci95_lower": summary["relative_squared_error_ci_low"],
        "ci95_upper": summary["relative_squared_error_ci_high"],
    }


def _plot_interval(axis, rows, mean_key, low_key, high_key, color, marker):
    means = np.asarray([row[mean_key] for row in rows], dtype=float)
    lower = np.asarray([row[low_key] for row in rows], dtype=float)
    upper = np.asarray([row[high_key] for row in rows], dtype=float)
    return axis.errorbar(
        [row["samples"] for row in rows], means, yerr=(means - lower, upper - means),
        color=color, marker=marker, linewidth=1.2, markersize=3.5, capsize=2,
    )


def plot_audits(inputs, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import PercentFormatter

    reports = []
    for source in inputs:
        path = Path(source)
        report = read_json(path / "audit_report.json" if path.is_dir() else path)
        if report.get("audit_schema_version") != AUDIT_SCHEMA_VERSION:
            raise ValueError(f"{path}: rerun audit with the prefix sampler and squared-error reporting")
        reports.append(report)
    if not reports:
        raise ValueError("At least one audit report is required")

    out = Path(out_dir)
    budgets = sorted({row["samples"] for report in reports for row in report["summary"]})
    table_rows = [_table_c7_row(report, row) for report in reports for row in report["summary"]
                  if row["samples"] == TABLE_C7_BUDGET]
    table_path = out / "table_c7_s400.csv"
    if len(table_rows) != len(reports) and table_path.exists():
        raise ValueError("This output directory has a Table C7 CSV; use a fresh output directory")

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.6), sharey=False)
    axes[2].sharey(axes[1])
    fig.subplots_adjust(left=.095, right=.98, bottom=.22, top=.80, wspace=.38)
    markers = ("o", "s", "^", "D", "P", "X")
    handles, labels = [], []
    for index, report in enumerate(reports):
        rows = sorted(report["summary"], key=lambda row: row["samples"])
        color, marker = f"C{index % 10}", markers[index % len(markers)]
        error = _plot_interval(axes[0], rows, "mean_relative_squared_error",
                               "relative_squared_error_ci_low", "relative_squared_error_ci_high",
                               color, marker)
        handles.append(error)
        labels.append(report["dataset"])
        axes[0].plot([row["samples"] for row in rows],
                     [row["theoretical_relative_squared_error"] for row in rows],
                     color=color, linestyle="--", linewidth=1.0)
        for axis, channel in zip(axes[1:], ("cross", "same")):
            metric = f"{channel}_overlap"
            if rows[0][f"mean_{metric}"] is not None:
                _plot_interval(axis, rows, f"mean_{metric}", f"{metric}_ci_low", f"{metric}_ci_high",
                               color, marker)

    # Keep the entire reported interval visible when a t interval crosses zero.
    if all(row["relative_squared_error_ci_low"] > 0 and row["theoretical_relative_squared_error"] > 0
           for report in reports for row in report["summary"]):
        axes[0].set_yscale("log")
    axes[0].set_title("(a) Coefficient error")
    axes[0].set_ylabel("Off-diagonal relative\nsquared Frobenius error")
    axes[1].set_title("(b) Cross-partition")
    axes[1].set_ylabel("Mean Top-K overlap")
    axes[2].set_title("(c) Same-partition")
    # Preserve full intervals on both overlap panels, including any t-interval overshoot.
    limits = [0.0, 1.0] + [row[f"{channel}_overlap_ci_{side}"]
                           for report in reports for row in report["summary"]
                           for channel in ("cross", "same") for side in ("low", "high")
                           if row[f"{channel}_overlap_ci_{side}"] is not None]
    axes[1].set_ylim(min(limits), max(limits))
    axes[1].yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    for axis in axes:
        axis.set_xscale("log", base=2)
        axis.set_xticks(budgets, [str(size) for size in budgets])
        axis.minorticks_off()
        axis.grid(axis="y", alpha=.25)
        if TABLE_C7_BUDGET in budgets:
            axis.axvline(TABLE_C7_BUDGET, color="0.55", linestyle=":", linewidth=.8, zorder=0)
    fig.supxlabel("Number of sampled forests, $S$", y=.04)
    handles.append(Line2D([0], [0], color="0.35", linestyle="--", linewidth=1))
    labels.append("Theoretical mean in (a)")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, .98),
               ncol=min(len(handles), 4), frameon=False, fontsize=8)

    out.mkdir(parents=True, exist_ok=True)
    try:
        for ext in ("png", "pdf", "svg"):
            fig.savefig(out / f"figure6_recomputed.{ext}", dpi=260)
        if len(table_rows) == len(reports):
            write_csv(table_path, table_rows)
    finally:
        plt.close(fig)
