# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build, as in CI
pip install -e ".[dev]"
pytest -q                                          # uses data/sample/products_sample.parquet, no download
pytest tests/test_data.py::test_split_never_shares_a_brand -q   # single test

# Full pipeline (needs the 7.8 GB Open Food Facts export in data/raw/food.parquet)
python -m foodcls.prepare --raw data/raw/food.parquet     # -> data/processed/products.parquet
python -m foodcls.experiments --target group_1 [--threads 4] [--config configs/experiments.yaml]
python -m foodcls.experiments --target group_2
python -m foodcls.report                                  # tables, figures, eda.json
python -m foodcls.errors --target group_1 [--n 50]       # error sample for manual review
```

All CLIs use paths relative to the repo root (`reports/`, `data/processed/`), so run them from
there. `pytest` has `pythonpath = ["src"]`. CI runs pytest on Python 3.12 only; no linter.

## Architecture

Package `src/foodcls/`. Data flows: raw Parquet -> `prepare` -> `products.parquet` (with a `split`
column) -> `experiments` -> `reports/` -> `report` / `errors`.

- `data.py`: DuckDB SQL extraction from the raw export (deterministic 1-in-N sample by hash of
  `code`), cleaning, duplicate removal, and `group_split` = 70/15/15 **grouped by brand**
  (`GroupShuffleSplit`). Tests assert no brand crosses splits.
- `features.py`: scikit-learn baselines (`majority`, `hgb`, `logreg`) built as one `Pipeline` per
  `(model, inputs)`, where `inputs` is `nutrients`, `text` or `both`.
- `torch_model.py`: fastText-style text branch (words, bigrams and char n-grams hashed with
  `zlib.crc32` into `buckets`, averaged by `nn.EmbeddingBag`) + nutrient MLP (`NutrientScaler`:
  log1p, median imputation, missing flags), fused by `FusionClassifier`. `TorchTrainer` is a
  hand-written loop: class-weighted CE, `SparseAdam` for the embedding and `AdamW` for dense layers,
  early stopping on validation macro-F1. Turning off one branch gives the ablation rows.
- `experiments.py`: reads `configs/experiments.yaml` (single source of truth for every run, seed
  and hyperparameter), writes `reports/results_<target>.csv` and test predictions to
  `reports/predictions/` (gitignored), plus training histories in `reports/history/`.
- `evaluate.py`: macro-F1/accuracy, per-class report, expected calibration error, confusion plots.

## Rules that the results depend on

- **No leakage:** categories, food-group tags, Nutri-Score and NOVA must never become inputs
  (a test checks the feature columns). Exact `(text, label)` duplicates are removed before the split.
- **Test set is scored once** for every configured run; model selection uses validation only.
- Random models run with seeds `[0, 1, 2]` and are reported as mean ± std.
- Text hashing must stay deterministic (`zlib.crc32`, not Python's salted `hash()`).
- The numbers in `README.md`, `MODEL_CARD.md` and `reports/results.md` are copied from the
  generated reports; if results change, update all three consistently.
- `data/sample/` is an ODbL-licensed extract of Open Food Facts; `data/raw/` and
  `data/processed/` are gitignored.
