# Experiment records and reporting

## Seeds and immutable inputs

- Split seed is used only by `prepare`, then fixed CSVs are reused.
- SVD seed controls randomized rectangular SVD.
- Forest seed controls the local NumPy root-sampling RNG.
- Model seed controls Python/NumPy/PyTorch initialization, dropout and shuffle.
- Approximation audit seeds derive from the base seed and repetition index. All budgets in a repetition share one forest sequence.

Fixed input files are SHA256-checked before training. `run_metrics.json` records the seed roles, input checksums, protocol, actual sample count, effective SVD rank, actual retained coefficients, parameter count, class weights, threshold and environment. PyTorch deterministic algorithms are enabled by default and may raise for unsupported CUDA operations; this is preferable to silently claiming deterministic execution. CPU behavior was tested; GPU equivalence and cross-version bitwise reproducibility were not established.

## Model selection and predictions

Only validation AUC selects the checkpoint and stopping point. Test predictions are generated after selecting that checkpoint, with evaluation mode/no gradients. Training history contains no per-epoch test metrics. Fixed threshold is 0.5 unless validation-only Macro-F1 tuning is selected. All test metrics must be regenerated from the saved continuous predictions and true labels.

Every result emitted here is a fresh run. Never populate the CSVs by copying manuscript means, reverse-engineering run values from an SD, or labeling the synthetic demo as a benchmark. Place actual manuscript-revision runs under a separate `results/` folder and archive the command/config/input versions used.

## Summary and uncertainty

`summarize` writes per-run rows and mean/SD, then matches reference/comparator runs only when the fixed input checksums and seed manifests agree exactly. It rejects duplicate pairing identities and mixed hyperparameters within a dataset/variant/protocol group. Separate different experiments into separate roots.

Paired differences are reference minus comparator. The script computes a paired Student-t 95% interval and paired t-test across runs, with Holm adjustment over all tests included in that invocation. These small-sample assumptions must be reported; a narrow seed-repeat CI on one fixed split does not quantify across-split uncertainty. The number of test edges is not the number of independent repeats. Zero empirical difference variance gives a degenerate sample interval, not proof of zero population uncertainty.

## Figure 6 and Table C7

From the repository root, run `python -m src.cli audit --help` and `python -m src.cli plot-audit --help`. Run `audit` separately for each archived split directory with budgets `50 100 200 400 800` and neighborhood budgets `--k-cross 16 --k-same 16`. Set `--repeats` and `--seed` to the documented audit settings. The audit uses the fixed `context.csv` for a disjoint split and `train.csv` for a shared split. It uses the manifest's `split_id`, or the directory name when the manifest omits one.

Each repetition draws one sequence of length `max(S)`. The estimate at budget `S` uses the first `S` forests of that sequence. `audit_per_repeat.csv` records the repetition seed and metrics for each budget. `audit_summary.csv` and `audit_report.json` record the means and two-sided 95% Student t intervals across repetitions for each plotted metric. The reported interval for a fixed budget describes Monte Carlo uncertainty on the archived context graph. The report also records the context checksum, the exact denominator `B_off`, the summed variance `V_off`, and the variance identity residual.

Pass all revised report directories to one `plot-audit` invocation. Figure 6(a) uses the empirical relative squared Frobenius error and its theoretical mean `V_off / (S B_off)`. Panels (b) and (c) show cross-partition and same-partition Top-K overlap. When every report contains the `S=400` budget, `table_c7_s400.csv` exports the same empirical mean and confidence limits used in Figure 6(a), together with the split ID, node and edge counts, denominator, variance sum, and actual repetition count. Reports generated with the earlier independent-budget design must be recomputed from their archived splits.

## Cost measurements

The measured total starts after input loading and includes graph construction, SVD, forest estimation, sparsification, model setup, training with validation, checkpoint restoration, and full test evaluation. Test scoring includes node encoding and prediction of all test interactions. Auxiliary diagnostic scoring and file serialization occur after the measured interval. The peak CPU RSS sampler records the main process every 10 ms and at stage boundaries. The GPU allocator reports allocated and reserved peaks independently. [The archive instructions](../reproducibility/README.md) specify the matched C8 measurement and export.

Algorithm 1 retains decoder graphs across batches until one backward pass per epoch; training memory is not bounded by decoder batch size alone. If `save_raw_estimate` is enabled, the raw support is retained for export and increases working memory. Default operation releases raw support before neural training. For matched peak-memory comparisons, launch each timed run in a fresh process; the convenience `repeat` command reuses a Python process and can retain allocator/runtime state from earlier runs.

## Materials required before claiming manuscript reproduction

Actual six-dataset source/version documentation; historical or newly declared corrected fixed splits; actual baseline implementations and tuning records; full run configurations; predictions; per-run metrics; timing/memory records; scripts recreating the final tables/figures. This repository supplies the machinery and examples, not the absent historical artifacts.
