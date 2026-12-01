from __future__ import annotations
import time
import numpy as np
from scipy import sparse
from sklearn.utils.extmath import randomized_svd
from .forest import signed_adjacency, sample_equilibrium, sparsify


def spectral_features(context, n_users, n_items, rank, seed, iterations=7):
    e = np.asarray(context)
    matrix = sparse.coo_matrix((e[:, 2], (e[:, 0], e[:, 1])),
                              shape=(n_users, n_items), dtype=np.float64).tocsr()
    effective = min(rank, n_users, n_items)
    u, s, vt = randomized_svd(matrix, n_components=effective, n_iter=iterations,
                             random_state=seed, flip_sign=True)
    x = np.vstack((u * np.sqrt(s), vt.T * np.sqrt(s))).astype(np.float32)
    return x, {"requested_rank": rank, "effective_rank": effective,
               "matrix_shape": [n_users, n_items], "singular_values": s.tolist(),
               "svd_seed": seed, "algorithm": "sklearn.randomized_svd"}


def preprocess(context, n_users, n_items, config):
    timing = {}
    t = time.perf_counter()
    adjacency = signed_adjacency(context, n_users, n_items)
    timing["graph_seconds"] = time.perf_counter() - t
    t = time.perf_counter()
    if config["spectral"]:
        x, svd_info = spectral_features(context, n_users, n_items, config["svd_rank"],
                                       config["seed_svd"], config["svd_iterations"])
    else:
        x = np.zeros((n_users + n_items, 1), dtype=np.float32)
        svd_info = {"skipped": True, "reason": "trainable-ID ablation"}
    timing["svd_seconds"] = time.perf_counter() - t
    if config["equilibrium"] or config["compatibility"]:
        t = time.perf_counter()
        qhat, forest_info = sample_equilibrium(adjacency, config["samples"], config["seed_forest"])
        timing["forest_seconds"] = time.perf_counter() - t
        t = time.perf_counter()
        cross, same, diagonal, qbar = sparsify(qhat, n_users, config["k_cross"],
                                             config["k_same"], config["selection"])
        timing["selection_seconds"] = time.perf_counter() - t
    else:
        n = n_users + n_items
        qhat = cross = same = qbar = sparse.csr_matrix((n, n), dtype=np.float64)
        diagonal = np.zeros(n)
        forest_info = {"skipped": True, "actual_samples": 0, "reason": "no equilibrium or EC"}
        timing.update(forest_seconds=0.0, selection_seconds=0.0)
    info = {"timing": timing, "svd": svd_info, "forest": forest_info,
            "retained_cross": cross.nnz, "retained_same": same.nnz, "retained_total": qbar.nnz,
            "nonzero_diagonal": int(np.count_nonzero(diagonal)),
            "mean_cross_neighbors": float(cross.nnz / len(diagonal)),
            "mean_same_neighbors": float(same.nnz / len(diagonal))}
    # Default training retains only O(nK) coefficients, not the full sampled support.
    returned_raw_estimate = qhat if config["save_raw_estimate"] else None
    return x, cross, same, diagonal, qbar, returned_raw_estimate, info


def compatibility(qbar, edges, n_users):
    return np.asarray(qbar[edges[:, 0], n_users + edges[:, 1]]).ravel().astype(np.float32)
