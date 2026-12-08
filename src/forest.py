# SPDX-License-Identifier: CC-BY-4.0
# Adapted algorithmically from SunYubo23/SigFJProp v1.0, src/forest.py.
# Authors of upstream work: Yubo Sun, Haoxin Sun, Zhongzhi Zhang.
# Changes: independent seeded RNG, streamed counts, raw estimator return, separate
# partition sparsification, deterministic ties, and explicit actual sample counts.
"""Rooted-forest estimation on the unsigned double cover; see UPSTREAM.md."""
from __future__ import annotations
import heapq
import time
import numpy as np
from scipy import sparse


def signed_adjacency(edges, n_users, n_items):
    e = np.asarray(edges, dtype=np.int64)
    n = n_users + n_items
    if e.ndim != 2 or e.shape[1] != 3:
        raise ValueError("Expected encoded edges [user, item, signed_label]")
    if np.any(e[:, 0] < 0) or np.any(e[:, 0] >= n_users) or np.any(e[:, 1] < 0) or np.any(e[:, 1] >= n_items):
        raise ValueError("Endpoint index outside its partition")
    if not np.isin(e[:, 2], [-1, 1]).all():
        raise ValueError("Only unit signed edges are supported")
    if len(set(map(tuple, e[:, :2]))) != len(e):
        raise ValueError("Duplicate endpoint pair in structural context")
    u, i, s = e[:, 0], n_users + e[:, 1], e[:, 2]
    return sparse.coo_matrix((np.r_[s, s], (np.r_[u, i], np.r_[i, u])), shape=(n, n), dtype=np.float64).tocsr()


def double_cover(adjacency):
    a = sparse.csr_matrix(adjacency, dtype=np.float64)
    if a.shape[0] != a.shape[1] or a.diagonal().any() or (a != a.T).nnz:
        raise ValueError("Expected symmetric, loop-free signed adjacency")
    if not np.isin(a.data, [-1.0, 1.0]).all():
        raise ValueError("Sampler supports simple unweighted signed graphs only")
    positive, negative = a.copy(), a.copy()
    positive.data = (positive.data > 0).astype(np.float64)
    negative.data = (negative.data < 0).astype(np.float64)
    positive.eliminate_zeros()
    negative.eliminate_zeros()
    return sparse.bmat([[positive, negative], [negative, positive]], format="csr")


def sample_equilibrium(adjacency, samples, seed, max_walk_steps=None):
    """Return the raw equilibrium estimate and metadata for one budget."""
    return next(sample_equilibrium_prefixes(adjacency, (samples,), seed, max_walk_steps))


def sample_equilibrium_prefixes(adjacency, budgets, seed, max_walk_steps=None):
    """Yield raw estimates at ascending budgets from one forest sequence.

    Unit root weights give killing probability 1/(degree+1). Last-exit pointers
    implement loop erasure as in the upstream sampler. Samples are sequential,
    each with one signed root observation per original node. No truncation or
    post-normalization is performed. A safety limit raises instead of biasing Q.
    """
    budgets = tuple(budgets)
    if not budgets or any(int(size) != size or size <= 0 for size in budgets):
        raise ValueError("Sample budgets must be positive integers")
    targets = sorted({int(size) for size in budgets})
    pending = iter(targets)
    next_target = next(pending)
    started = time.perf_counter()
    elapsed = 0.0
    lift = double_cover(adjacency)
    n = adjacency.shape[0]
    degrees = np.diff(lift.indptr)
    rng = np.random.default_rng(seed)
    counts = [{} for _ in range(n)]
    steps = 0
    for sample_count in range(1, targets[-1] + 1):
        in_forest = np.zeros(2 * n, dtype=bool)
        roots = np.full(2 * n, -1, dtype=np.int64)
        successor = np.full(2 * n, -1, dtype=np.int64)
        for source in range(n):
            node = source
            while not in_forest[node]:
                steps += 1
                if max_walk_steps is not None and steps > max_walk_steps:
                    raise RuntimeError("Forest walk limit exceeded; no biased/truncated estimate was returned")
                if rng.random() < 1.0 / (degrees[node] + 1.0):
                    in_forest[node] = True
                    roots[node] = node
                    break
                start = lift.indptr[node]
                successor[node] = lift.indices[start + rng.integers(degrees[node])]
                node = successor[node]
            root = roots[node]
            node = source
            while not in_forest[node]:
                in_forest[node] = True
                roots[node] = root
                node = successor[node]
        for source in range(n):
            root = int(roots[source])
            target, sign = root % n, 1 if root < n else -1
            row = counts[source]
            row[target] = row.get(target, 0) + sign
        if sample_count != next_target:
            continue
        rows, cols, values = [], [], []
        for row_id, row in enumerate(counts):
            for col_id, count in row.items():
                if count:
                    rows.append(row_id)
                    cols.append(col_id)
                    values.append(count / sample_count)
        estimate = sparse.coo_matrix((values, (rows, cols)), shape=(n, n)).tocsr()
        entries = sum(len(row) for row in counts)
        elapsed += time.perf_counter() - started
        yield estimate, {
            "requested_samples": sample_count, "actual_samples": sample_count,
            "forest_seed": int(seed), "walk_steps": steps,
            "root_dictionary_entries": entries, "raw_nonzeros": estimate.nnz,
            "seconds": elapsed, "sampler": "sequential-rooted-forest-unit-killing",
        }
        started = time.perf_counter()
        next_target = next(pending, None)


def _largest(entries, k):
    # Heap selection O(candidate_count * log(k)); lower column ID wins ties.
    return heapq.nlargest(k, entries, key=lambda pair: (abs(pair[1]), -pair[0])) if k else []


def sparsify(estimate, n_users, k_cross=16, k_same=16, mode="partition"):
    if min(k_cross, k_same) < 0 or mode not in {"partition", "unified"}:
        raise ValueError("Invalid neighborhood budgets or selection mode")
    q = sparse.csr_matrix(estimate, copy=True)
    q.eliminate_zeros()
    if q.shape[0] != q.shape[1] or not 0 < n_users < q.shape[0]:
        raise ValueError("Invalid partition dimensions")
    data = {"cross": ([], [], []), "same": ([], [], [])}
    diagonal = q.diagonal().copy()
    for row in range(q.shape[0]):
        entries = [(int(q.indices[j]), float(q.data[j])) for j in range(q.indptr[row], q.indptr[row + 1])
                   if q.indices[j] != row]
        if mode == "unified":
            selected = _largest(entries, k_cross + k_same)
        else:
            cross = [(c, v) for c, v in entries if (c < n_users) != (row < n_users)]
            same = [(c, v) for c, v in entries if (c < n_users) == (row < n_users)]
            selected = _largest(cross, k_cross) + _largest(same, k_same)
        for col, value in selected:
            name = "cross" if (col < n_users) != (row < n_users) else "same"
            rr, cc, vv = data[name]
            rr.append(row)
            cc.append(col)
            vv.append(value)
    channels = {name: sparse.coo_matrix((vv, (rr, cc)), shape=q.shape).tocsr()
                for name, (rr, cc, vv) in data.items()}
    retained = channels["cross"] + channels["same"] + sparse.diags(diagonal, format="csr")
    return channels["cross"], channels["same"], diagonal, retained.tocsr()


def normalize_channel(channel, epsilon=1e-12):
    denominator = np.asarray(abs(channel).sum(axis=1)).ravel() + epsilon
    return sparse.diags(1.0 / denominator) @ channel
