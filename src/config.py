from __future__ import annotations
from pathlib import Path
import yaml

DEFAULTS = {
    "dataset": "demo", "split_dir": "data/demo/shared", "output_dir": "outputs/demo",
    "configuration_status": "reference_configuration_not_published_results",
    "svd_rank": 32, "svd_iterations": 7, "hidden_dim": 32, "encoder_width": 64,
    "decoder_width": 64, "dropout": 0.2, "decoder_dropout": 0.1,
    "samples": 400, "k_cross": 16, "k_same": 16, "selection": "partition",
    "variant": "full", "learning_rate": 0.001, "weight_decay": 0.00001,
    "l2_coefficient": 0.0, "batch_size": 2048, "max_epochs": 500, "patience": 30,
    "min_delta": 0.0, "seed_model": 42, "seed_forest": 23, "seed_svd": 19,
    "class_weighted": True, "gate": True, "equilibrium": True, "compatibility": True,
    "spectral": True, "aggregation": "gated", "self_term": "identity", "normalize_channels": True,
    "threshold_mode": "fixed", "threshold": 0.5, "device": "cpu", "threads": 1,
    "deterministic": True, "save_raw_estimate": False,
}

VARIANTS = {
    "full": {}, "no_eq": {"equilibrium": False, "compatibility": False},
    "no_se": {"spectral": False}, "unified": {"selection": "unified"},
    "no_gate": {"gate": False}, "no_ec": {"compatibility": False},
    "no_cw": {"class_weighted": False}, "ec_only": {"equilibrium": False},
    "direct": {"aggregation": "direct"},
}


def load_config(path=None, overrides=None):
    config = dict(DEFAULTS)
    if path:
        given = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        unknown = set(given) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown configuration keys: {sorted(unknown)}")
        config.update(given)
    config.update({k: v for k, v in (overrides or {}).items() if v is not None})
    if config["variant"] not in VARIANTS:
        raise ValueError(f"Unknown variant {config['variant']}")
    config.update(VARIANTS[config["variant"]])
    for key in ("svd_rank", "svd_iterations", "hidden_dim", "encoder_width", "decoder_width", "samples",
                "batch_size", "max_epochs", "patience", "threads"):
        if int(config[key]) != config[key] or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if any(config[key] < 0 or int(config[key]) != config[key] for key in ("k_cross", "k_same")):
        raise ValueError("Retention budgets must be nonnegative integers")
    if config["threshold_mode"] not in {"fixed", "validation_macro_f1"}:
        raise ValueError("Unknown threshold mode")
    if not 0 <= config["threshold"] <= 1:
        raise ValueError("threshold must be between zero and one")
    if config["aggregation"] not in {"gated", "direct"} or config["self_term"] not in {"identity", "equilibrium"}:
        raise ValueError("Unknown aggregation/self-term setting")
    if not (0 <= config["dropout"] < 1 and 0 <= config["decoder_dropout"] < 1):
        raise ValueError("Dropout rates must be in [0,1)")
    if config["learning_rate"] <= 0 or min(config["weight_decay"], config["l2_coefficient"]) < 0:
        raise ValueError("Invalid optimizer configuration")
    return config
