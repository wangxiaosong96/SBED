"""Export C.6 counts, sign distributions, coverage, seeds and edge-file hashes."""
from __future__ import annotations

import argparse
from pathlib import Path

from src.archive import disjoint_manifest_rows, read_split_catalog
from src.io import write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--catalog", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        splits = read_split_catalog(args.catalog, args.root)
        rows = disjoint_manifest_rows(splits)
        if not rows:
            raise ValueError("No archived disjoint splits were listed")
        write_csv(args.out, rows)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Exported {len(rows)} verified disjoint splits to {args.out}.")


if __name__ == "__main__":
    main()
