from __future__ import annotations
from pathlib import Path
import csv
import random
import threading
import time
import numpy as np
import psutil
from scipy import sparse
import torch
import torch.nn.functional as F
from . import __version__
from .data import load_splits
from .io import write_json, read_json, write_csv, versions
from .metrics import evaluate, choose_threshold, ec_coverage
from .model import SBED
from .preprocessing import preprocess, compatibility


class PeakRSS:
    """Process RSS sampled throughout preprocessing, training, and scoring."""
    def __init__(self):
        self.process = psutil.Process()
        self.peak = self.process.memory_info().rss
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self.stop_event.wait(0.01):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __enter__(self):
        self.thread.start()
        return self

    def mark(self):
        self.peak = max(self.peak, self.process.memory_info().rss)
        return int(self.peak)

    def __exit__(self, *args):
        self.mark()
        self.stop_event.set()
        self.thread.join()


def set_seed(config):
    random.seed(config["seed_model"])
    np.random.seed(config["seed_model"])
    torch.manual_seed(config["seed_model"])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config["seed_model"])
    torch.set_num_threads(config["threads"])
    torch.use_deterministic_algorithms(config["deterministic"])
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def predict_probabilities(model, encoded, coefficients, batch_size, device):
    model.eval()
    outputs = []
    with torch.no_grad():
        z = model.encode()
        for begin in range(0, len(encoded), batch_size):
            e = encoded[begin:begin + batch_size]
            users = torch.as_tensor(e[:, 0], dtype=torch.long, device=device)
            items = torch.as_tensor(e[:, 1], dtype=torch.long, device=device)
            ec = torch.as_tensor(coefficients[begin:begin + batch_size], dtype=torch.float32, device=device)
            outputs.append(torch.sigmoid(model.decode(z, users, items, ec)).cpu().numpy())
    return np.concatenate(outputs) if outputs else np.empty(0)


def train(config):
    output = Path(config["output_dir"])
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Run directory is not empty: {output}; use a new output path")
    output.mkdir(parents=True, exist_ok=True)
    splits, encoded, mapping, split_info = load_splits(config["split_dir"])
    set_seed(config)
    device = torch.device(config["device"])
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable; select --device cpu")
    n_users, n_items = len(mapping["users"]), len(mapping["items"])
    context = encoded.get("context", encoded["train"])
    supervision_name = "supervision" if "supervision" in encoded else "train"
    supervision = encoded[supervision_name]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    timings = {}
    with PeakRSS() as memory:
        synchronize(device)
        total_start = time.perf_counter()
        start = time.perf_counter()
        x, cross, same, diagonal, qbar, qhat, prep_info = preprocess(context, n_users, n_items, config)
        timings["preprocessing_seconds"] = time.perf_counter() - start
        preprocessing_peak = memory.mark()
        coefficients = {name: compatibility(qbar, es, n_users) for name, es in encoded.items()}
        model = SBED(x, n_users, cross, same, diagonal, config).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
        y = torch.as_tensor((supervision[:, 2] == 1).astype(np.float32), device=device)
        positive, negative = int((supervision[:, 2] == 1).sum()), int((supervision[:, 2] == -1).sum())
        wpos, wneg = len(supervision) / (2 * positive), len(supervision) / (2 * negative)
        weights = torch.where(y == 1, wpos, wneg) if config["class_weighted"] else torch.ones_like(y)
        users = torch.as_tensor(supervision[:, 0], dtype=torch.long, device=device)
        items = torch.as_tensor(supervision[:, 1], dtype=torch.long, device=device)
        ecs = torch.as_tensor(coefficients[supervision_name], dtype=torch.float32, device=device)
        generator = np.random.default_rng(config["seed_model"])
        history, best_state = [], None
        best_auc, best_epoch, stale = -np.inf, 0, 0
        synchronize(device)
        start_training = time.perf_counter()
        for epoch in range(1, config["max_epochs"] + 1):
            synchronize(device)
            epoch_start = time.perf_counter()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            z = model.encode()
            order = generator.permutation(len(supervision))
            loss = z.new_zeros(())
            # Algorithm 1: one update per epoch, all decoder graphs retained.
            for begin in range(0, len(order), config["batch_size"]):
                ids = torch.as_tensor(order[begin:begin + config["batch_size"]], device=device)
                logits = model.decode(z, users[ids], items[ids], ecs[ids])
                loss = loss + F.binary_cross_entropy_with_logits(logits, y[ids], weight=weights[ids], reduction="sum") / len(order)
            if config["l2_coefficient"]:
                loss = loss + config["l2_coefficient"] * sum(p.square().sum() for p in model.parameters())
            loss.backward()
            optimizer.step()
            synchronize(device)
            update_seconds = time.perf_counter() - epoch_start
            validation_start = time.perf_counter()
            val_prob = predict_probabilities(model, encoded["val"], coefficients["val"], config["batch_size"], device)
            val_auc = evaluate(encoded["val"][:, 2], val_prob, config["threshold"])["auc"]
            synchronize(device)
            history.append({"epoch": epoch, "loss": float(loss.detach().cpu()), "validation_auc": val_auc,
                            "update_seconds": update_seconds,
                            "validation_seconds": time.perf_counter() - validation_start})
            if val_auc > best_auc + config["min_delta"]:
                best_auc, best_epoch, stale = val_auc, epoch, 0
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            else:
                stale += 1
            if epoch == 1 or epoch % 10 == 0:
                print(f"epoch={epoch} loss={history[-1]['loss']:.6f} validation_auc={val_auc:.6f}", flush=True)
            if stale >= config["patience"]:
                break
        synchronize(device)
        timings["training_and_validation_seconds"] = time.perf_counter() - start_training
        if best_state is None:
            raise RuntimeError("No valid validation checkpoint")
        model.load_state_dict(best_state)
        synchronize(device)
        scoring_start = time.perf_counter()
        val_prob = predict_probabilities(model, encoded["val"], coefficients["val"], config["batch_size"], device)
        threshold = choose_threshold(encoded["val"][:, 2], val_prob) if config["threshold_mode"] == "validation_macro_f1" else config["threshold"]
        probabilities, metrics = {"val": val_prob}, {}
        test_start = None
        test_seconds = None
        for name in (supervision_name, "val", "test"):
            if name == "test":
                synchronize(device)
                test_start = time.perf_counter()
            if name not in probabilities:
                probabilities[name] = predict_probabilities(model, encoded[name], coefficients[name], config["batch_size"], device)
            if name == "test":
                synchronize(device)
                test_seconds = time.perf_counter() - test_start
            metrics[name] = evaluate(encoded[name][:, 2], probabilities[name], threshold)
            metrics[name]["ec_coverage"] = ec_coverage(encoded[name][:, 2], coefficients[name])
        synchronize(device)
        timings["final_scoring_seconds"] = time.perf_counter() - scoring_start
        timings["test_inference_seconds"] = test_seconds
        timings["total_seconds"] = time.perf_counter() - total_start
        peak_rss = memory.mark()
    result = {"implementation_version": __version__, "result_status": "new_reference_run_not_historical_paper_reproduction",
              "dataset": config["dataset"], "variant": config["variant"], "protocol": split_info["protocol"],
              "seeds": {k: config[k] for k in ("seed_model", "seed_forest", "seed_svd")},
              "split_files": split_info["files"], "best_epoch": best_epoch, "stopped_epoch": len(history),
              "best_validation_auc": best_auc, "selected_threshold": float(threshold), "metrics": metrics,
              "timing": timings, "preprocessing": prep_info,
              "class_weights_from_supervision": {"positive": float(wpos), "negative": float(wneg), "enabled": config["class_weighted"]},
              "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
              "memory": {"peak_cpu_rss_bytes": peak_rss, "preprocessing_peak_cpu_rss_bytes": preprocessing_peak,
                         "cpu_measurement": "process RSS sampled every 10 ms, includes runtime baseline",
                         "peak_gpu_allocated_bytes": int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None,
                         "peak_gpu_reserved_bytes": int(torch.cuda.max_memory_reserved(device)) if device.type == "cuda" else None},
              "timing_scope": "preprocessing, model setup, training/validation and final scoring; input loading and output serialization excluded",
              "environment": versions(), "config": config}
    # Serialization is outside the measured total runtime.
    write_json(output / "config_resolved.json", config)
    write_json(output / "run_metrics.json", result)
    write_json(output / "node_mapping.json", mapping)
    write_json(output / "input_manifest.json", split_info)
    write_csv(output / "training_history.csv", history)
    np.save(output / "features.npy", x)
    sparse.save_npz(output / "qbar.npz", qbar)
    sparse.save_npz(output / "cross.npz", cross)
    sparse.save_npz(output / "same.npz", same)
    np.save(output / "diagonal.npy", diagonal)
    if config["save_raw_estimate"]:
        sparse.save_npz(output / "qhat_raw.npz", qhat)
    torch.save(best_state, output / "checkpoint.pt")
    for name, p in probabilities.items():
        write_csv(output / f"predictions_{name}.csv", (
            {"user": e.user, "item": e.item, "true_sign": e.sign, "positive_score": float(score),
             "negative_score": float(1 - score), "predicted_sign": 1 if score >= threshold else -1,
             "ec": float(coef)} for e, score, coef in zip(splits[name], p, coefficients[name])))
    print(f"saved={output} best_epoch={best_epoch} test_auc={metrics['test']['auc']:.6f}", flush=True)
    return result


def infer(run_dir, pairs_path, output_path, device="cpu"):
    run = Path(run_dir)
    config, mapping = read_json(run / "config_resolved.json"), read_json(run / "node_mapping.json")
    device = torch.device(device)
    model = SBED(np.load(run / "features.npy"), len(mapping["users"]), sparse.load_npz(run / "cross.npz"),
                 sparse.load_npz(run / "same.npz"), np.load(run / "diagonal.npy"), config).to(device)
    model.load_state_dict(torch.load(run / "checkpoint.pt", map_location=device, weights_only=True))
    umap = {v: k for k, v in enumerate(mapping["users"])}
    imap = {v: k for k, v in enumerate(mapping["items"])}
    with Path(pairs_path).open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if not {"user", "item"}.issubset(reader.fieldnames or []):
            raise ValueError("Prediction CSV needs user,item columns")
        pairs = [(r["user"].strip(), r["item"].strip()) for r in reader]
    if not pairs:
        raise ValueError("Empty prediction input")
    unknown = [(u, i) for u, i in pairs if u not in umap or i not in imap]
    if unknown:
        raise ValueError(f"Unseen endpoints are unsupported in this transductive model, e.g. {unknown[:3]}")
    encoded = np.asarray([(umap[u], imap[i], 0) for u, i in pairs])
    ec = compatibility(sparse.load_npz(run / "qbar.npz"), encoded, len(umap))
    p = predict_probabilities(model, encoded, ec, config["batch_size"], device)
    threshold = read_json(run / "run_metrics.json")["selected_threshold"]
    write_csv(output_path, ({"user": u, "item": i, "positive_score": float(score),
                             "negative_score": float(1 - score), "predicted_sign": 1 if score >= threshold else -1}
                            for (u, i), score in zip(pairs, p)))
