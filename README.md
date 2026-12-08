# SBED: Signed Bipartite Equilibrium Learning

An executable, auditable **reference implementation assembled from the SBED manuscript and the public SigFJProp v1.0 code**. It includes signed biadjacency SVD features, rooted-forest estimation, partition-aware Top-K, gated aggregation, an equilibrium-compatibility decoder, fixed-split utilities, approximation audits, and per-run reporting.

## Reproduction status

This is a new reference implementation, **not the historical code used to produce the submitted manuscript tables**. The six benchmark datasets, historical split files, trained weights and historical per-run logs were not supplied. No published performance numbers are embedded, reconstructed or claimed as reproduced. `configs/*.yaml` for the six benchmarks record manuscript-reference settings, not newly validated best configurations. The only bundled data and verification outputs are explicitly labeled synthetic engineering examples.

To support reproduction of a manuscript revision, run this code on the actual benchmark files and archive the resulting fixed splits, configurations, predictions and run manifests. If these runs differ from earlier tables, update the paper to the actual results. Installing or publishing this repository alone does not validate historical numerical claims.

## Installation

Python 3.10+; CPU operation is supported. For an NVIDIA GPU choose a PyTorch build appropriate to the machine from https://pytorch.org/get-started/locally/.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[plots]"
```

`requirements-tested.txt` records the direct dependency versions actually used for the supplied CPU validation. GPU execution and the six benchmarks have not been validated here. No torch-scatter, torch-sparse, torch-geometric or compiled extension is required.

## Quick start

Run from this repository's root. The output directory must be new to prevent overwriting prior experiments.

```bash
sbed validate --split-dir data/demo/shared
sbed train --config configs/demo.yaml
sbed demo --out-dir outputs/synthetic_demo --with-audit
python -m unittest discover -s tests -v
```

Equivalent entry point: `python src/main.py train --config configs/demo.yaml`.

## Data input and fixed splits

Input signed CSV schema:

```csv
user,item,sign
u0,i0,1
u0,i1,-1
u1,i0,-1
```

User and item identifiers use separate namespaces, even when their text is identical. Labels must be -1 or +1. Unknown/unobserved pairs are **not** converted into negative-sign edges. Exact duplicate pairs are counted and deduplicated during preparation; conflicting signs cause an error unless an explicit conflict-dropping policy is selected.

```bash
sbed prepare --input data/raw/review.csv --out-dir data/processed/review/split_00 --seed 17 --source-url "ACTUAL_DATA_SOURCE" --source-version "ACTUAL_VERSION" --label-definition "ACTUAL_LABEL_DEFINITION"
sbed validate --split-dir data/processed/review/split_00
sbed train --config configs/review.yaml
```

The preparation command creates immutable `train.csv`, `val.csv`, `test.csv`, and a checksum/provenance manifest. Its **new** split algorithm reserves a randomized edge cover in training and then selects class-stratified holdouts from remaining edges. It does not claim to recreate historical or official benchmark splits. If the historical split files are available, supply them instead and validate them. Evaluation fails if held-out endpoints are absent from structural context, if splits overlap, or if required evaluation classes are missing.

Optional strict disjoint structural-context/supervision audit:

```bash
sbed prepare --input data/raw/review.csv --out-dir data/processed/review/disjoint_00 --seed 17 --protocol disjoint --context-fraction 0.8
sbed train --config configs/review.yaml --split-dir data/processed/review/disjoint_00 --output-dir outputs/review_disjoint
```

This also creates `context.csv` and `supervision.csv`; only context edges enter SVD and forest preprocessing, while only supervision edges enter the training loss. The same context is used for validation and testing. Other methods must use the same information budget for a controlled comparison.

## Training and matched ablations

```bash
sbed repeat --config configs/review.yaml --out-dir results/review_reference --seeds 42 43 44 45 46 --variants full unified no_gate no_ec no_eq no_se no_cw
sbed summarize --run-root results/review_reference --out-dir results/review_tables
```

The repeats use the existing fixed split files. Model seeds follow `--seeds`; forest and SVD seeds increment from their configured bases and are identical across variants at the corresponding run index. This is seed-repeat uncertainty conditional on the supplied split, not uncertainty across independently resampled datasets. To study split variation, prepare and run several distinct fixed split directories and archive each manifest.

Supported variants: `full`, `unified`, `no_gate`, `no_ec`, `no_eq`, `no_se`, `no_cw`, `ec_only`, `direct`. These are explicit controls within this implementation; they are not complete reimplementations of external baselines such as SigFJProp or GegenNet.

Every training run saves:

| File | Contents |
| --- | --- |
| `config_resolved.json` | Final settings and seed roles |
| `run_metrics.json` | Validation-selected checkpoint, test metrics, EC coverage, time and memory |
| `input_manifest.json` | Exact input checksums and coverage checks |
| `training_history.csv` | Training loss and validation AUC; no per-epoch test selection |
| `predictions_*.csv` | Endpoint IDs, true signs, continuous scores, predicted signs and EC |
| `checkpoint.pt` | Best validation state |
| `node_mapping.json`, `features.npy`, sparse NPZ files | Exact transductive inference context |

AUC uses continuous positive-sign scores. Macro-F1 uses a fixed threshold of 0.5 by default. `threshold_mode: validation_macro_f1` tunes only on the validation predictions of the selected checkpoint. Negative-class AP uses labels `1[sign=-1]` and scores `1-p`; AP is not mislabeled as trapezoidal PR-AUC. Weighted-loss scores are not claimed to be calibrated confidence estimates.

## Figure 6 approximation audit

```bash
sbed audit --split-dir data/demo/shared --out-dir outputs/demo_audit --dataset synthetic_demo --samples 50 100 200 400 800 --repeats 20 --k-cross 4 --k-same 4
sbed plot-audit --inputs outputs/demo_audit --out-dir outputs/demo_figures
```

On actual Review/Senate/House1to10 data, replace `--split-dir` and `--dataset` and use the intended K values. The dense exact computation defaults to a maximum of 2,500 nodes and fails explicitly above that limit.

The audit uses the **raw unsparsified** estimator. Every off-diagonal entry is evaluated, including unsampled coefficients treated as zero; numerator and denominator both exclude the diagonal. Each sample size/repetition has an independent recorded sampling seed. The script compares empirical squared Frobenius error with the estimator-specific identity `sum_{a!=b}(r_ab-q_ab^2)/S`, writes per-repeat and aggregate CSVs, and computes coefficient magnitudes and Top-K boundary gaps. The plot reads these outputs; no reported manuscript curve values are built in. See [the method notes](docs/method_implementation.md).

## Inference

```bash
sbed predict --run-dir outputs/demo --pairs data/demo/shared/test.csv --output outputs/demo_new_predictions.csv
```

The supplied candidate CSV needs `user,item`. Extra sign columns are ignored for inference. Previously unseen endpoints raise an error because this is a static transductive sign predictor, not an inductive or interaction-existence model.

## Cost and implementation choices

The sampler is a transparent sequential Python/NumPy implementation with explicit independent RNG control, intended for correctness and auditability. It is not an optimized replacement for the upstream parallel sampler, and the manuscript runtime claims have not been reproduced. Large graphs can require substantial preprocessing time and O(nS) root-counter memory. Default training releases the raw sampled support and retains O(nK) coefficients. Enabling `save_raw_estimate` retains additional raw-support memory for export.

The training procedure follows Algorithm 1's one-update-per-epoch design: decoder forward calls are batched, while all corresponding autograd graphs are retained until the single backward pass. Batch size does not bound total decoder activation memory. Process RSS is sampled; GPU allocated/reserved peaks are recorded when applicable. Timing includes preprocessing, setup, training/validation and final scoring, while input loading and final serialization are excluded. Compare other methods only under a matched scope.

## Attribution and documentation

- [Upstream provenance and exact changes](UPSTREAM.md)
- [Data processing and source documentation](docs/dataset_preprocessing.md)
- [Equation-to-code mapping and limitations](docs/method_implementation.md)
- [Experiment artifacts and reporting](docs/reproducibility.md)
- [GitHub upload instructions in Chinese](docs/GitHub_upload_zh.md)
- [Actual validation report](validation/VALIDATION.md)

SigFJProp: Yubo Sun, Haoxin Sun, Zhongzhi Zhang, *SigFJProp: Lightweight and Scalable Signed Graph Learning via Opinion Dynamics*, DOI: https://doi.org/10.1145/3770855.3817624. Code: https://github.com/SunYubo23/SigFJProp. Inspected archive: https://doi.org/10.5281/zenodo.20485242.

Newly written files are under MIT except the adapted forest module and retained upstream references, whose attribution and archive CC-BY-4.0 notice are preserved. See [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). No benchmark-data license is granted by this repository.
