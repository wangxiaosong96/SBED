# Appendix C.6 reproducibility

This release records a new structural-context audit with the published SBED implementation at commit `247e7a379a804d4be8885044c92608367ae72ff2` and `scripts/run_c6.py`. It uses newly generated fixed splits. Consult `c6_release_status.json` for the datasets, protocols, and repetitions with completed, validated runs.

| File or directory | Contents |
| --- | --- |
| `disjoint_split_manifest.csv` | Split IDs, source and edge-file SHA-256 values, outer and context seeds, edge counts by sign, realized context-to-supervision ratios, and endpoint coverage checks |
| `split_catalog.csv` | Shared and Disjoint split locations relative to the experiment archive generated locally |
| `c6_run_plan.csv` | Planned model, forest, and SVD seeds for both protocols and variants |
| `c6_per_run_metrics.csv` | Held-out scores recomputed from available prediction records and checksums of those records |
| `c6_run_configurations.json` | Resolved configurations and software versions for validated runs, with archive-relative paths |
| `table_c5_new_reference.csv` | Sample means and SDs across five repetitions and a paired 95% Student t interval for the Full-minus-w/o-EC difference. A dataset and protocol are included after all five pairs are verified. |
| `c6_review/` | Review edge splits and original run records, with configurations, training histories, and predictions from the validation-selected checkpoints |
| `movielens_1m_split_membership.csv.gz` | MovieLens-1M partition assignments keyed by the 1-based row number in the official `ratings.dat`. Each row specifies `context`, `supervision`, `val`, or `test`. The two training partitions form the Shared training set. |

## Dataset sources

- **Review.** The published signed benchmark from SBGNN is pinned to commit `c946af3bf689228c1885e6abf3a5bb6ff5cdc2fd`. The labels are taken from the signed edge file. See `review_source_license.txt` for the upstream repository notice. [Source](https://github.com/huangjunjie-cs/SBGNN/blob/c946af3bf689228c1885e6abf3a5bb6ff5cdc2fd/experiments-data/review-cikm2021.txt)
- **MovieLens-1M.** Download the original `ml-1m.zip` from GroupLens. We map ratings 4 and 5 to positive signs and ratings 1 through 3 to negative signs. Generate all MovieLens-1M edge-level files and linked predictions locally, in accordance with the source's redistribution terms. The release includes the split membership index, regeneration procedure, and file checksums. [Official dataset](https://grouplens.org/datasets/movielens/1m/) · [Terms](https://files.grouplens.org/datasets/movielens/ml-1m-README.txt)

## Repeat the audit

From the repository root, use Python 3.12 and the recorded CPU dependencies.

```text
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.9.1+cpu"
python -m pip install -r reproducibility/c6_requirements.txt
python -m scripts.run_c6 prepare
python -m scripts.run_c6 train --dataset Review
python -m scripts.run_c6 train --dataset MovieLens-1M
python -m scripts.run_c6 publish --out outputs/c6_public
```

`prepare` downloads the sources and verifies their SHA-256 values. If downloading is unavailable, place the original `review-cikm2021.txt` and `ml-1m.zip` in one directory and pass its path with `--source-dir`.

The local archive is `outputs/c6_reference/`. The split manifest's `*_file` columns are relative to that directory. MovieLens-1M splits appear under `splits/movielens_1m/` and predictions and logs under `runs/movielens_1m/`. The `public_review_split_dir` column identifies the separately archived Review copies in this repository. The same outer train, validation, and test files are used in Shared and Disjoint. Validation AUC selects checkpoints. ROC-AUC is computed from continuous scores and Macro-F1 uses a threshold of 0.5. Each protocol uses five matched model, forest, and SVD seed sets on a fixed outer split. The paired interval quantifies variability across these seed sets.

The training command can be rerun after an interruption and skips complete runs. If an interrupted run left an incomplete directory, move that run directory aside before retrying. The public export validates prediction identities and signs against the archived split files before it recomputes metrics. It publishes only completed run records, with per-edge records for Review and aggregate records for MovieLens-1M. Copy the contents of `outputs/c6_public/` into `reproducibility/` for a later release.
