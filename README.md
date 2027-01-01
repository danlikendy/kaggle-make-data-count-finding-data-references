# Make Data Count · Finding data references

[Inspect the predictions](https://danlikendy.github.io/kaggle-make-data-count-finding-data-references/) · [Extraction rules](src/simple_pipeline.py) · [Regression tests](tests/test_doi.py) · [Competition](https://www.kaggle.com/competitions/make-data-count-finding-data-references)

Which datasets did a paper create or reuse? This rule-based baseline extracts DOIs and accession candidates from XML and PDF text. It labels a mention **Primary** for newly generated data or **Secondary** for reused data.

## What the archived predictions contain

The checked-in [submission.csv](submission.csv) predates the fixes below. Its 607 rows cover 29 distinct article identifiers. In 25 articles the paper’s own DOI appears as a dataset. The counts below describe the file, including rows that may be wrong.

| Rows | Primary | Secondary | Total |
|---|---:|---:|---:|
| Archived | 191 | 416 | 607 |
| Article DOI matches | 10 | 15 | 25 |
| Remaining after that check alone | 181 | 401 | 582 |

The last row is arithmetic on the archive. Rerunning the current extractor can also change which mentions receive labels. Estimating precision and recall requires independently annotated references.

## Reproduce the audit

From the repository root, run `python3 scripts/audit_submission.py`. It uses the standard library and leaves the CSV unchanged.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt pytest
python -m pytest -q tests/test_doi.py
python src/simple_pipeline.py
```

The last command runs synthetic examples. For a small corpus run, use `python src/run_pipeline.py test` with training files under `data/train/XML` or `data/train/PDF`. The full runner writes to `submission.csv`. Run it in a separate checkout to preserve the archive.

## How the rules decide

1. Split on line breaks and sentence-ending punctuation followed by whitespace. A cue in one sentence cannot label every dataset in the paper. This heuristic can miss context across sentences or section headings.
2. Skip the article’s own DOI and ignore accession matches inside DOI spans. Compare DOI case variants together while retaining the selected spelling.
3. Use the first matching trigger family, checking Primary first. Without a trigger, use a local section cue or abstain.
4. Resolve repeated mentions by the largest rule weight. Primary wins equal weights. The weights encode precedence, not calibrated probabilities.

A useful next experiment would compare sentence and paragraph context on the same held-out articles. Group XML and PDF versions by article ID before splitting, and score identifier extraction separately from the role assigned to each correct match.
