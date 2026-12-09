# Data format and provenance

The supplied files are the prepared paper splits, not a new random split. Retro is the year-split benchmark from [Retrieval-Retro](https://github.com/HeewoongNoh/Retrieval-Retro). The Ceder corpus is derived from the text-mined inorganic synthesis resources described by Kononova et al., *Text-mined dataset of inorganic materials synthesis recipes*, Scientific Data 6, 203 (2019). Please cite the source datasets as well as RECIPE when using these inputs.

| Dataset | Train | Validation | Test | Precursor vocabulary |
|---|---:|---:|---:|---:|
| Retro | 24,034 | 1,842 | 2,558 | 798 |
| Ceder | 44,736 | 2,254 | 2,934 | 1,037 |

Each `<dataset>_split.csv` has `target`, `precursor_ids`, and `type` columns. The prepared files also retain source DOI and year metadata. `target` is a chemical formula; `precursor_ids` is a Python-list-style sequence of integer IDs; `type` is `train`, `val`, or `test`. `<dataset>_precursor_id.json` maps consecutive zero-based IDs to records whose first field is the precursor formula.

The `.npz` generator outputs contain `train`, `val`, and `test` arrays with shape `(split_rows, vocabulary_size)`. Arrays preserve CSV row order within each split and column order by precursor ID. Their fixed hashes are in `assets/manifest.json`. An array with the correct shape can still be misaligned if rows or IDs were reordered: use the matching files from the same bundle.

The loader uses only target formula, labels, and the fixed split. Corpus frequency features are derived from training labels. Charges, DOIs, years, and test labels are not model input features. DOI/year metadata is retained for provenance, not as a model input.

The MIT license covers the authors' code, not third-party data. Source dataset terms remain applicable.
