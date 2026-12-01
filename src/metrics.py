from __future__ import annotations
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_recall_fscore_support, confusion_matrix


def evaluate(signs, probabilities, threshold=0.5):
    y = (np.asarray(signs) == 1).astype(np.int64)
    p = np.asarray(probabilities, dtype=np.float64)
    if p.shape != y.shape or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid probability vector")
    pred = (p >= threshold).astype(np.int64)
    precision, recall, f1, support = precision_recall_fscore_support(y, pred, labels=[0, 1], zero_division=0)
    both = len(np.unique(y)) == 2
    return {"auc": float(roc_auc_score(y, p)) if both else None,
            "macro_f1": float(f1_score(y, pred, labels=[0, 1], average="macro", zero_division=0)),
            "positive_ap": float(average_precision_score(y, p)) if both else None,
            "negative_ap": float(average_precision_score(1 - y, 1 - p)) if both else None,
            "negative_precision": float(precision[0]), "negative_recall": float(recall[0]),
            "negative_f1": float(f1[0]), "positive_precision": float(precision[1]),
            "positive_recall": float(recall[1]), "positive_f1": float(f1[1]),
            "negative_count": int(support[0]), "positive_count": int(support[1]),
            "confusion_matrix_order_negative_positive": confusion_matrix(y, pred, labels=[0, 1]).tolist(),
            "threshold": float(threshold)}


def choose_threshold(signs, probabilities):
    """Exact validation Macro-F1 optimization with tie-aware O(n log n) sorting."""
    p = np.asarray(probabilities, dtype=np.float64)
    y = (np.asarray(signs) == 1).astype(np.int64)
    order = np.argsort(-p, kind="stable")
    scores, targets = p[order], y[order]
    ends = np.r_[np.flatnonzero(scores[:-1] != scores[1:]), len(scores) - 1]
    tp = np.r_[0, np.cumsum(targets)[ends]]
    selected = np.r_[0, ends + 1]
    fp = selected - tp
    fn, tn = y.sum() - tp, (len(y) - y.sum()) - fp
    fpos = np.divide(2 * tp, 2 * tp + fp + fn, out=np.zeros_like(tp, dtype=float), where=(2 * tp + fp + fn) > 0)
    fneg = np.divide(2 * tn, 2 * tn + fp + fn, out=np.zeros_like(tp, dtype=float), where=(2 * tn + fp + fn) > 0)
    thresholds = np.r_[np.nextafter(scores[0], np.inf), scores[ends]]
    # An above-one threshold means predict no positives; inference accepts it.
    quality = (fpos + fneg) / 2
    best = np.flatnonzero(np.isclose(quality, quality.max(), rtol=0, atol=1e-12))
    return float(thresholds[best[np.argmin(abs(thresholds[best] - 0.5))]])


def ec_coverage(signs, coefficients):
    signs, coefficients = np.asarray(signs), np.asarray(coefficients)
    result = {}
    for name, mask in (("all", np.ones(len(signs), dtype=bool)), ("positive", signs == 1), ("negative", signs == -1)):
        count = int(mask.sum())
        result[name] = {"count": count, "nonzero": int(np.count_nonzero(coefficients[mask])),
                        "fraction": float(np.count_nonzero(coefficients[mask]) / count) if count else None}
    return result
