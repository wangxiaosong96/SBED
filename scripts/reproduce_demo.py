"""Repository-root convenience wrapper; install the package before running."""
import sys
from sbed.cli import main

if __name__ == "__main__":
    main(["demo", "--out-dir", "outputs/synthetic_demo", "--with-audit", *sys.argv[1:]])
