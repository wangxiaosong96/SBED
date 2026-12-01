from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
from .config import load_config, VARIANTS
from .data import prepare, Edge, save_edges, load_splits
from .io import write_json


def demo_edges(seed=123, n_users=24, n_items=24):
    """Synthetic engineering example, explicitly unrelated to benchmark results."""
    rng = np.random.default_rng(seed)
    edges = []
    for u in range(n_users):
        for i in range(n_items):
            if rng.random() < 0.48:
                sign = 1 if u % 2 == i % 2 else -1
                if rng.random() < 0.12:
                    sign *= -1
                edges.append(Edge(f"u{u:02}", f"i{i:02}", sign))
    return edges


def parser():
    p = argparse.ArgumentParser(description="SBED auditable reference implementation")
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("prepare", help="Create fixed CSV splits and a provenance manifest")
    d.add_argument("--input", required=True)
    d.add_argument("--out-dir", required=True)
    d.add_argument("--seed", type=int, default=17)
    d.add_argument("--val-fraction", type=float, default=.1)
    d.add_argument("--test-fraction", type=float, default=.1)
    d.add_argument("--protocol", choices=["shared", "disjoint"], default="shared")
    d.add_argument("--context-fraction", type=float, default=.8)
    d.add_argument("--conflicts", choices=["error", "drop"], default="error")
    d.add_argument("--rating-column")
    d.add_argument("--positive-min", type=float, default=4.0)
    d.add_argument("--exclude-rating", type=float, action="append", default=[])
    d.add_argument("--user-column", default="user")
    d.add_argument("--item-column", default="item")
    d.add_argument("--sign-column", default="sign")
    d.add_argument("--source-url")
    d.add_argument("--source-version")
    d.add_argument("--label-definition")
    v = sub.add_parser("validate", help="Verify disjointness, checksums, classes and context endpoint coverage")
    v.add_argument("--split-dir", required=True)
    t = sub.add_parser("train", help="Train one model with validation-only checkpoint selection")
    t.add_argument("--config", required=True)
    t.add_argument("--split-dir")
    t.add_argument("--output-dir")
    t.add_argument("--variant", choices=list(VARIANTS))
    t.add_argument("--device")
    t.add_argument("--seed", type=int)
    t.add_argument("--forest-seed", type=int)
    t.add_argument("--svd-seed", type=int)
    r = sub.add_parser("repeat", help="Matched seed repetitions on existing fixed splits")
    r.add_argument("--config", required=True)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    r.add_argument("--variants", choices=list(VARIANTS), nargs="+", default=["full"])
    r.add_argument("--device")
    a = sub.add_parser("audit", help="Compute exact-vs-raw forest errors and theoretical MSE")
    a.add_argument("--split-dir", required=True)
    a.add_argument("--out-dir", required=True)
    a.add_argument("--dataset")
    a.add_argument("--samples", type=int, nargs="+", default=[50, 100, 200, 400, 800])
    a.add_argument("--repeats", type=int, default=20)
    a.add_argument("--seed", type=int, default=100)
    a.add_argument("--k-cross", type=int, default=16)
    a.add_argument("--k-same", type=int, default=16)
    a.add_argument("--max-exact-nodes", type=int, default=2500)
    plot = sub.add_parser("plot-audit", help="Draw Figure-6-style panels only from computed audit JSON")
    plot.add_argument("--inputs", nargs="+", required=True)
    plot.add_argument("--out-dir", required=True)
    report = sub.add_parser("summarize", help="Generate per-run, mean/SD and paired statistics tables")
    report.add_argument("--run-root", required=True)
    report.add_argument("--out-dir", required=True)
    report.add_argument("--reference", default="full")
    predict = sub.add_parser("predict", help="Score supplied candidate pairs with known endpoints")
    predict.add_argument("--run-dir", required=True)
    predict.add_argument("--pairs", required=True)
    predict.add_argument("--output", required=True)
    predict.add_argument("--device", default="cpu")
    demo = sub.add_parser("demo", help="Run a clearly labeled synthetic engineering example")
    demo.add_argument("--out-dir", required=True)
    demo.add_argument("--epochs", type=int, default=25)
    demo.add_argument("--with-audit", action="store_true")
    demo.add_argument("--protocol", choices=["shared", "disjoint"], default="shared")
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "prepare":
        manifest = prepare(args.input, args.out_dir, seed=args.seed, val_fraction=args.val_fraction,
            test_fraction=args.test_fraction, protocol=args.protocol, context_fraction=args.context_fraction,
            conflict_policy=args.conflicts, rating_column=args.rating_column, positive_min=args.positive_min,
            exclude_ratings=args.exclude_rating, user_column=args.user_column, item_column=args.item_column,
            sign_column=args.sign_column)
        manifest["data_provenance"] = {"source_url": args.source_url, "source_version": args.source_version,
                                        "label_definition": args.label_definition}
        write_json(Path(args.out_dir) / "split_manifest.json", manifest)
        print(f"Prepared fixed splits: {args.out_dir}")
    elif args.command == "validate":
        _, _, mapping, info = load_splits(args.split_dir)
        print(f"VALID: users={len(mapping['users'])} items={len(mapping['items'])} protocol={info['protocol']}")
        print(info["coverage"])
    elif args.command == "train":
        from .training import train
        cfg = load_config(args.config, {"split_dir": args.split_dir, "output_dir": args.output_dir,
            "variant": args.variant, "device": args.device, "seed_model": args.seed,
            "seed_forest": args.forest_seed, "seed_svd": args.svd_seed})
        train(cfg)
    elif args.command == "repeat":
        from .training import train
        base = load_config(args.config)
        if len(args.seeds) != len(set(args.seeds)):
            raise ValueError("Repeated seed values would duplicate run identities")
        for variant in args.variants:
            for idx, seed in enumerate(args.seeds):
                cfg = load_config(args.config, {"variant": variant, "seed_model": seed,
                    "seed_forest": base["seed_forest"] + idx, "seed_svd": base["seed_svd"] + idx,
                    "device": args.device, "output_dir": str(Path(args.out_dir) / base["dataset"] / variant / f"seed_{seed}")})
                train(cfg)
    elif args.command == "audit":
        from .audit import audit
        audit(args.split_dir, args.out_dir, args.samples, args.repeats, args.seed, args.k_cross, args.k_same,
              args.max_exact_nodes, args.dataset)
    elif args.command == "plot-audit":
        from .audit import plot_audits
        plot_audits(args.inputs, args.out_dir)
    elif args.command == "summarize":
        from .reporting import summarize
        summarize(args.run_root, args.out_dir, args.reference)
    elif args.command == "predict":
        from .training import infer
        infer(args.run_dir, args.pairs, args.output, args.device)
    elif args.command == "demo":
        from .training import train
        root = Path(args.out_dir)
        if root.exists() and any(root.iterdir()):
            raise FileExistsError("Use a fresh directory for the synthetic demo")
        save_edges(root / "input" / "synthetic_edges.csv", demo_edges())
        manifest = prepare(root / "input" / "synthetic_edges.csv", root / "splits", seed=17,
                           protocol=args.protocol, context_fraction=.7)
        manifest["data_origin"] = "synthetic procedural example; not a published benchmark"
        manifest["generator_seed"] = 123
        write_json(root / "splits" / "split_manifest.json", manifest)
        cfg = load_config(overrides={"dataset": "synthetic_demo", "split_dir": str(root / "splits"),
            "output_dir": str(root / "run"), "svd_rank": 8, "samples": 50, "k_cross": 4, "k_same": 4,
            "max_epochs": args.epochs, "patience": 10})
        train(cfg)
        if args.with_audit:
            from .audit import audit, plot_audits
            audit(root / "splits", root / "audit", samples=[20, 80], repeats=10, k_cross=4, k_same=4,
                  dataset="synthetic_demo")
            plot_audits([root / "audit"], root / "figures")


if __name__ == "__main__":
    main()
