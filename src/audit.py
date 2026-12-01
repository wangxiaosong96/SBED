"""Independent rooted-forest audit for Figure 6; never uses hard-coded errors."""
from __future__ import annotations
from pathlib import Path
import time
import numpy as np
from scipy.linalg import solve
from scipy.stats import t as student_t
from .data import load_splits
from .forest import signed_adjacency, sample_equilibrium
from .io import write_json, write_csv, versions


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
    result, gaps = {"cross": [], "same": []}, {"cross": [], "same": []}
    for row in range(len(matrix)):
        for name, k, mask in (("cross", k_cross, (np.arange(len(matrix)) < n_users) != (row < n_users)),
                              ("same", k_same, (np.arange(len(matrix)) < n_users) == (row < n_users))):
            mask = mask.copy()
            mask[row] = False
            ids = np.flatnonzero(mask)
            order = np.lexsort((ids, -abs(matrix[row, ids])))
            ranked = ids[order]
            result[name].append(set(ranked[:k].tolist()))
            if k > 0 and len(ranked) > k:
                gaps[name].append(float(abs(matrix[row, ranked[k - 1]]) - abs(matrix[row, ranked[k]])))
    return result, gaps


def audit(split_dir, out_dir, samples=(50, 100, 200, 400, 800), repeats=20, seed=100,
          k_cross=16, k_same=16, max_exact_nodes=2500, dataset=None):
    if repeats < 2 or any(int(s) != s or s < 1 for s in samples) or min(k_cross, k_same) < 0:
        raise ValueError("Require >=2 repetitions, positive sample sizes and nonnegative budgets")
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Audit output is nonempty; use a fresh directory")
    _, encoded, mapping, split_info = load_splits(split_dir)
    n_users, n_items = len(mapping["users"]), len(mapping["items"])
    if n_users + n_items > max_exact_nodes:
        raise ValueError("Exact dense audit exceeds max_exact_nodes; use a small graph or raise the explicit limit")
    context = encoded.get("context", encoded["train"])
    adjacency = signed_adjacency(context, n_users, n_items)
    q, r, residual = exact_equilibrium(adjacency)
    off_q = off_diagonal(q)
    denominator_squared = float(np.square(off_q).sum())
    if denominator_squared <= 0:
        raise ValueError("Off-diagonal relative error is undefined for this graph")
    variance = r - q * q
    np.fill_diagonal(variance, 0)
    if variance.min() < -1e-10:
        raise RuntimeError("Numerical inconsistency in exact variance computation")
    variance_sum = float(np.maximum(variance, 0).sum())
    target_sets, gaps = exact_sets(q, n_users, k_cross, k_same)
    rows, summary = [], []
    for sample_count in samples:
        group = []
        for rep in range(repeats):
            forest_seed = int(np.random.SeedSequence([seed, int(sample_count), rep]).generate_state(1)[0])
            qhat, info = sample_equilibrium(adjacency, int(sample_count), forest_seed)
            estimate = qhat.toarray()
            square_error = float(np.square(off_diagonal(estimate - q)).sum())
            estimated_sets, _ = exact_sets(estimate, n_users, k_cross, k_same)
            overlap = {}
            for name in ("cross", "same"):
                overlap[name] = float(np.mean([len(a & b) / len(a) if a else 1.0
                    for a, b in zip(target_sets[name], estimated_sets[name])]))
            row = {"samples": int(sample_count), "repeat": rep, "forest_seed": forest_seed,
                   "actual_samples": info["actual_samples"], "squared_frobenius_error_offdiag": square_error,
                   "relative_frobenius_error_offdiag": float(np.sqrt(square_error / denominator_squared)),
                   "cross_overlap": overlap["cross"], "same_overlap": overlap["same"],
                   "walk_steps": info["walk_steps"], "sampling_seconds": info["seconds"]}
            rows.append(row)
            group.append(row)
        mse = np.asarray([a["squared_frobenius_error_offdiag"] for a in group])
        half_ci = float(student_t.ppf(0.975, repeats - 1) * mse.std(ddof=1) / np.sqrt(repeats))
        summary.append({"samples": int(sample_count), "repeats": repeats,
            "mean_squared_error_offdiag": float(mse.mean()), "mse_ci_low": float(mse.mean() - half_ci),
            "mse_ci_high": float(mse.mean() + half_ci), "theoretical_mse_offdiag": variance_sum / sample_count,
            "mean_relative_error": float(np.mean([a["relative_frobenius_error_offdiag"] for a in group])),
            "std_relative_error": float(np.std([a["relative_frobenius_error_offdiag"] for a in group], ddof=1)),
            "rms_relative_error": float(np.sqrt(mse.mean() / denominator_squared)),
            "theoretical_rms_relative_error": float(np.sqrt(variance_sum / sample_count / denominator_squared)),
            "mean_cross_overlap": float(np.mean([a["cross_overlap"] for a in group])),
            "mean_same_overlap": float(np.mean([a["same_overlap"] for a in group]))})
        print(f"audit S={sample_count}: measured_MSE={mse.mean():.6g} theory={variance_sum/sample_count:.6g}", flush=True)
    def quantiles(values):
        return dict(zip(["min", "q05", "median", "q95", "max"], np.quantile(values, [0, .05, .5, .95, 1]).tolist())) if len(values) else None
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "audit_per_repeat.csv", rows)
    write_csv(out / "audit_summary.csv", summary)
    report = {"dataset": dataset or Path(split_dir).name, "result_status": "fresh_audit_not_published_figure_values",
              "split_files": split_info["files"], "protocol": split_info["protocol"], "base_seed": seed,
              "n_users": n_users, "n_items": n_items, "k_cross": k_cross, "k_same": k_same,
              "exact_solver_residual_frobenius": residual, "offdiagonal_denominator_squared": denominator_squared,
              "single_forest_offdiagonal_variance_sum": variance_sum,
              "coefficient_magnitude_quantiles": quantiles(abs(off_q[~np.eye(len(q), dtype=bool)])),
              "boundary_gaps": {name: quantiles(values) for name, values in gaps.items()},
              "overlap_definition": "all candidate coefficients ranked by magnitude, including zero ties; lower node ID wins ties; denominator=min(K, candidate_count)",
              "error_definition": "all offdiagonal entries of raw unsparsified estimate; missing coefficients equal zero",
              "environment": versions(), "summary": summary}
    write_json(out / "audit_report.json", report)
    return report


def plot_audits(inputs, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from .io import read_json
    reports = [read_json(Path(p) / "audit_report.json" if Path(p).is_dir() else p) for p in inputs]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for report in reports:
        rows = report["summary"]
        xs = [r["samples"] for r in rows]
        line = axes[0].errorbar(xs, [r["mean_relative_error"] for r in rows],
            yerr=[r["std_relative_error"] for r in rows], marker="o", capsize=3, label=report["dataset"])
        color = line[0].get_color()
        axes[1].plot(xs, [r["mean_cross_overlap"] for r in rows], "o-", color=color, label=report["dataset"] + " cross")
        axes[1].plot(xs, [r["mean_same_overlap"] for r in rows], "s--", color=color, label=report["dataset"] + " same")
    axes[0].set_ylabel("Relative Frobenius error (off-diagonal)")
    axes[1].set_ylabel("Top-K overlap")
    for ax in axes:
        ax.set_xlabel("Number of independently sampled forests")
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(out / f"figure6_recomputed.{ext}", dpi=200)
    plt.close(fig)
