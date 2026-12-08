# Dataset provenance and preprocessing

## Current data status

No Review, Senate, Bonanza, House1to10, MovieLens-1M or Amazon-Book raw/processed benchmark file was supplied. Their original acquisition versions and historical preprocessing cannot be inferred from the manuscript or the SigFJProp code. The example in `data/demo` is synthetic and must not be described as benchmark evidence.

For each real dataset, archive the actual source URL, release/accession/version, access date, raw-file checksum, label meaning, filtering rules, input/retained counts, mappings, split files, and relevant redistribution conditions. If a processed file was adopted from another method's repository, identify that processed release rather than claiming to have reconstructed it from original raw records.

The `prepare` command records provided source metadata and exact CSV hashes. It accepts signed `user,item,sign` input by default. `--user-column`, `--item-column` and `--sign-column` handle other header names explicitly. Rows retain their original string identifiers; the model uses deterministic sorted maps with separate user/item namespaces and global item offset M. Mapping uses endpoint identities only, not validation/test signs.

## Implemented filtering

- Missing endpoint strings and signed labels other than -1/+1 cause an error.
- Repeated identical endpoint/sign records are deduplicated and counted.
- Opposing signs for the same endpoint pair cause an error by default. With `--conflicts drop`, all records of that pair are excluded and the number of conflicting pairs is logged. No implicit majority or last-record rule is applied.
- No unobserved pair becomes a negative-sign example.
- No degree/core filter is silently applied. If a benchmark protocol requires one, implement it explicitly, record before/after counts, and preserve the script/version.

Optional rating conversion is explicit, not automatic:

```bash
sbed prepare --input data/raw/ratings.csv --rating-column rating --positive-min 4 --out-dir data/processed/ratings_including3
sbed prepare --input data/raw/ratings.csv --rating-column rating --positive-min 4 --exclude-rating 3 --out-dir data/processed/ratings_excluding3
```

These commands respectively treat remaining ratings below 4 as negative, or first exclude 3. They define different retained populations and require separate source documentation and evaluation. They do not establish how any historical benchmark was made.

## New coverage-preserving split algorithm

1. Permute all retained pairs with the explicit split seed. Reserve a pair whenever it covers a previously uncovered user or item. This reserves an edge cover without consulting signs.
2. From unreserved pairs, sample positive and negative validation/test counts separately, approximately matching the requested fractions within each class. Reserved pairs always stay in training.
3. If coverage reservation leaves insufficient holdout examples in a class, fail and request a different fraction/seed or explicitly revised protocol. Do not silently break coverage or the requested class counts.
4. Store `train.csv`, `val.csv`, `test.csv`, actual class counts, reserved-edge count, source checksum and file checksums.

This coverage-first procedure is a transparent new protocol, not a reconstruction of an unspecified historical random split. Existing official/historical splits can be supplied in the same schema; the loader validates them instead of resampling.

## Coverage checks

Require U_val union U_test subset U_context and I_val union I_test subset I_context. All pair sets are checked for overlap. Supplied fixed split duplicates or checksum changes cause an error. Validation/test and supervision need both classes for the configured evaluation.

Under the shared protocol, context=supervision=train. Under `--protocol disjoint`, a second coverage reserve inside the outer training set forms structural context, which is expanded to the requested fraction; all remaining training pairs form disjoint supervision. Context and supervision must exactly partition outer training and retain consistent labels. Context contains every target endpoint and remains fixed for validation/test. Compare methods using identical context/supervision files.

If historical splits fail these checks, preserve their original files, document the discrepancy, and rerun affected experiments on a clearly versioned corrected protocol. A textual coverage statement cannot replace this verification.
