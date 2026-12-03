# Synthetic test data

Every file in this folder (and `src/data/sciglass_curated.parquet`) is **synthetic test data**:
a small sample whose compositions and property values were randomly perturbed, with patent IDs
replaced by `FAKE-xxxx`, titles and URLs replaced, and company names kept as code letters.
It exists so the project builds, tests and demos without the real datasets.
**Do not use it for design decisions.** `trained_models.json` was retrained on this data with
`training/train_glass_models.py`, so its CV R² values are meaningless.

To use real data, replace these files locally (they are embedded at compile time with
`include_str!`), then `touch` them before `cargo build` so cargo notices the change.
