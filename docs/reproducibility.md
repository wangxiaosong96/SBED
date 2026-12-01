# Experiment records and reporting

## Seeds and immutable inputs

- Split seed is used only by `prepare`, then fixed CSVs are reused.
- SVD seed controls randomized rectangular SVD.
- Forest seed controls the local NumPy root-sampling RNG.
- Model seed controls Python/NumPy/PyTorch initialization, dropout and shuffle.
- Approximation audit seeds derive from (base seed, sample size, repetition).

Fixed input files are SHA256-checked before training. `run_metrics.json` records the seed roles, input checksums, protocol, actual sample count, effective SVD rank, actual retained coefficients, parameter count, class weights, threshold and environment. PyTorch deterministic algorithms are enabled by default and may raise for unsupported CUDA operations; this is preferable to silently claiming deterministic execution. CPU behavior was tested; GPU equivalence and cross-version bitwise reproducibility were not established.

## Model selection and predictions

Only validation AUC selects the checkpoint and stopping point. Test predictions are generated after selecting that checkpoint, with evaluation mode/no gradients. Training history contains no per-epoch test metrics. Fixed threshold is 0.5 unless validation-only Macro-F1 tuning is selected. All test metrics must be regenerated from the saved continuous predictions and true labels.

Every result emitted here is a fresh run. Never populate the CSVs by copying manuscript means, reverse-engineering run values from an SD, or labeling the synthetic demo as a benchmark. Place actual manuscript-revision runs under a separate `results/` folder and archive the command/config/input versions used.

## Summary and uncertainty

`summarize` writes per-run rows and mean/SD, then matches reference/comparator runs only when the fixed input checksums and seed manifests agree exactly. It rejects duplicate pairing identities and mixed hyperparameters within a dataset/variant/protocol group. Separate different experiments into separate roots.

Paired differences are reference minus comparator. The script computes a paired Student-t 95% interval and paired t-test across runs, with Holm adjustment over all tests included in that invocation. These small-sample assumptions must be reported; a narrow seed-repeat CI on one fixed split does not quantify across-split uncertainty. The number of test edges is not the number of independent repeats. Zero empirical difference variance gives a degenerate sample interval, not proof of zero population uncertainty.

## Cost measurements

The measured total starts after input loading and includes graph construction, SVD, forest estimation, sparsification, model setup, training/validation to early stopping and final scoring. Final output serialization is excluded. Test inference includes node encoding plus prediction of all supplied test pairs. CUDA synchronization is used at timed stage boundaries. State/config export is not included. The peak CPU RSS sampler uses 10-ms polling and includes the process/runtime baseline; it can miss shorter spikes. GPU allocated/reserved peaks use PyTorch counters. A comparison needs matched hardware, warm-up policy, thread counts, stopping rules, I/O boundaries and preprocessing inclusion.

Algorithm 1 retains decoder graphs across batches until one backward pass per epoch; training memory is not bounded by decoder batch size alone. If `save_raw_estimate` is enabled, the raw support is retained for export and increases working memory. Default operation releases raw support before neural training. For matched peak-memory comparisons, launch each timed run in a fresh process; the convenience `repeat` command reuses a Python process and can retain allocator/runtime state from earlier runs.

## Materials required before claiming manuscript reproduction

Actual six-dataset source/version documentation; historical or newly declared corrected fixed splits; actual baseline implementations and tuning records; full run configurations; predictions; per-run metrics; timing/memory records; scripts recreating the final tables/figures. This repository supplies the machinery and examples, not the absent historical artifacts.
