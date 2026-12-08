# SBED

PyTorch implementation for **Efficient Signed Bipartite Graph Learning via Equilibrium Dynamics**. SBED estimates the sign of an interaction using signed bipartite spectral features, forest-based equilibrium estimates, and partition-aware Top-K neighborhoods.

## Install and run

[中文上传说明](docs/GitHub_upload_zh.md)

From the repository root:

```bash
python -m pip install -r requirements.txt
python -m src.cli validate --split-dir data/demo/disjoint
python -m src.cli demo --out-dir outputs/smoke --epochs 2 --with-audit
```

The example uses synthetic interactions and runs on CPU. It exercises split validation, training, scoring, timing, and approximation auditing. For CUDA experiments, install the PyTorch build that matches the measurement host and select the CUDA device explicitly.

## Fixed splits and recorded runs

The paper uses Review, Senate, Bonanza, House1to10, MovieLens-1M, and Amazon-Book. This code package includes reference configurations and the synthetic example. The manuscript archive requires the corresponding fixed edge files and actual per-run results.

Each archived split has `train.csv`, `val.csv`, and `test.csv`. A Disjoint split also has `context.csv` and `supervision.csv`. Each edge record contains `user,item,sign` with sign `-1` or `+1`. The validation command checks edge separation, labels, endpoint coverage, and any recorded file hashes.

Shared experiments use outer training edges for both graph construction and supervision. In Disjoint experiments, the context edges build the graph and the supervision edges enter the loss. In both settings, validation and test interactions are excluded from the structural graph. Checkpoints are selected by validation ROC-AUC.

`train` saves the resolved configuration, split checksums, seeds, predictions, and `run_metrics.json`. Start a fresh process for each Table C8 trial. The `repeat` command is available for accuracy experiments.

## Archive and table export

[Archive instructions](reproducibility/README.md) describe the fixed-split and run catalogs, the timing boundaries, and the baseline measurement interface. The catalogs reference the original files and logs.

```bash
python -m scripts.export_release --out-dir outputs/archive_check
```

The export records missing evidence in `release_status.json`. With verified inputs, it generates the C.6 split manifest and the six-dataset run index. Table C8 contains mean ± sample SD for the matched MovieLens-1M and Amazon-Book comparisons. The hardware, software versions, and memory scopes are recorded in `table_c8_environment.json`.

[Dataset preparation](docs/dataset_preprocessing.md) · [Method details](docs/method_implementation.md) · [Figure 6 and Table C7](README_Figure6_zh.md)

## Citation

```bibtex
@unpublished{wang2026sbed,
  title = {Efficient Signed Bipartite Graph Learning via Equilibrium Dynamics},
  author = {Wang, Xiaosong and Gu, Lichuan},
  year = {2026},
  note = {Manuscript}
}
```

We thank the authors of [SigFJProp](https://github.com/SunYubo23/SigFJProp) for sharing their implementation. For correspondence, contact [Lichuan Gu](mailto:glc@ahau.edu.cn).
