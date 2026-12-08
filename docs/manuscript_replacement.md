# Manuscript replacement text

## Page 24 · Data availability during the code release

The verified public commit currently provides the implementation and reference workflow. This sentence is suitable for that version.

> The SBED implementation, data preparation and evaluation utilities, reference configurations, and a synthetic example are available at https://github.com/wangxiaosong96/SBED/tree/4088be9ae0783d8816bf413db59b267866a8f69b.

After uploading the updated code, cite its actual fixed commit if the archive still contains code and examples only.

## Page 37 · Appendix C.6

Use this wording once the C.6 manifest and corresponding archived edge files are present in the cited commit.

> Within each fixed outer training, validation, and test partition, we divide the training edges into disjoint structural-context and supervision subsets, with a target context-to-supervision ratio of 1:1. We reserve sufficient context edges to cover the endpoints and keep the outer validation and test sets fixed. The realized subset sizes, sign counts, context-to-supervision ratios, split seeds, and endpoint-coverage checks are recorded in the archived split manifest at reproducibility/disjoint_split_manifest.csv. The manifest lists the corresponding file paths and SHA-256 checksums.

Describe sign-stratified context allocation only if the archived split procedure and records establish that rule.

## Pages 22 and 40 · Section 4.5 and Table C8

Once actual measurements have been exported, use this Section 4.5 sentence.

> Table C8 reports the end-to-end runtime and peak memory for the five methods on MovieLens-1M and Amazon-Book. Each entry is the mean and sample standard deviation over five repetitions matched by data split and run seed. Appendix C.8 specifies the computing environment and measurement boundaries.

### C.8 End-to-End Runtime and Peak Memory

> We measured each repetition in a fresh process using the same hardware and software environment within the comparison. The timed interval starts after loading the fixed split files and includes method-specific preprocessing and setup, training and validation through restoration of the selected checkpoint, and evaluation on the full test split. We synchronize the CUDA device at the measurement boundaries. Peak CPU memory is the absolute resident set size of the main process, sampled every 10 ms and at stage boundaries. Peak GPU memory is the maximum device allocation reported by PyTorch on the selected CUDA device during the same interval. We convert byte counts to MiB. The release records the CPU and GPU models, VRAM, Python, PyTorch, CUDA and driver versions, and thread settings used for the comparison.

Include the actual computing environment from `table_c8_environment.json` in C.8. Replace the existing Table C8 entries with `table_c8.csv` after completing the matched measurements.

## Data availability after publishing the verified experiment archive

Use the following paragraph with the immutable GitHub commit link printed by the exporter. Link to the commit that contains the real catalogs, splits, run records, and derived artifacts.

> The versioned SBED reproducibility archive is available at the following GitHub commit. It includes the fixed benchmark splits and their checksums, the resolved configurations and random seeds, and per-run evaluation and efficiency records. The archive also provides the computing environment and the commands used to regenerate the reported tables and figures.
