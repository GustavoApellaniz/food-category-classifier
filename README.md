# Food Category Classifier

[![Tests](https://github.com/GustavoApellaniz/food-category-classifier/actions/workflows/tests.yml/badge.svg)](https://github.com/GustavoApellaniz/food-category-classifier/actions/workflows/tests.yml)

**Can a model tell what kind of food a product is from its label alone?**
This project trains and evaluates classifiers that predict a product's food group
(dairy, cereals, beverages, sugary snacks…) from its **ingredient list** and its
**nutrition table**, using ~203,000 products from [Open Food Facts](https://world.openfoodfacts.org).

It compares scikit-learn baselines with a PyTorch model written from scratch, with a
leakage-free split, three seeds per model, an input ablation, and a manual review of
the model's errors.

## The problem

Open Food Facts is a collaborative database: volunteers scan and enter products, and
many products end up without a category. Without a category, comparisons between
similar products and parts of the Nutri-Score computation are weaker. Predicting the
category automatically is a **data-quality problem**, the same kind of problem as in
my [ExcelFlow](https://github.com/GustavoApellaniz/ExcelFlow) project, solved here with
machine learning. Open Food Facts runs its own category predictor
([Robotoff](https://github.com/openfoodfacts/robotoff)); this project is an independent,
smaller study of the same question.

**Targets.** The two levels of the Open Food Facts food groups (based on the French
PNNS classification):

- `group_1`: 10 classes, e.g. `milk-and-dairy-products`, `sugary-snacks`;
- `group_2`: 40 sub-classes, e.g. `cheese`, `breakfast-cereals`, `fruit-juices`.

**Inputs.** Product name + ingredient list (as written on the pack, in any language)
and 8 nutrients per 100 g (energy, fat, saturated fat, carbohydrates, sugars, fibre,
protein, salt).

## Results

Test set: 32,161 products from brands never seen in training. Mean ± standard
deviation over 3 seeds where the model is random; logistic regression is deterministic,
so it ran once.

### Food group, 10 classes (`group_1`)

| Model | Inputs | Runs | Val macro-F1 | Test macro-F1 | Test accuracy |
|---|---|---|---|---|---|
| Majority class | – | 1 | 0.034 | 0.034 | 0.206 |
| LogisticRegression | nutrients | 1 | 0.570 | 0.573 | 0.641 |
| PyTorch MLP | nutrients | 3 | 0.674 ± 0.008 | 0.670 ± 0.008 | 0.749 |
| HistGradientBoosting | nutrients | 3 | 0.701 ± 0.003 | 0.706 ± 0.003 | 0.778 |
| PyTorch fastText-style | text | 3 | 0.833 ± 0.001 | 0.825 ± 0.001 | 0.877 |
| TF-IDF + LogisticRegression | text | 1 | 0.830 | 0.834 | 0.875 |
| TF-IDF + LogisticRegression | text + nutrients | 1 | 0.834 | 0.836 | 0.877 |
| **PyTorch fusion** | **text + nutrients** | 3 | **0.851 ± 0.000** | **0.842 ± 0.001** | **0.890** |

### Food sub-group, 40 classes (`group_2`)

| Model | Inputs | Runs | Val macro-F1 | Test macro-F1 | Test accuracy |
|---|---|---|---|---|---|
| Majority class | – | 1 | 0.004 | 0.004 | 0.090 |
| LogisticRegression | nutrients | 1 | 0.343 | 0.348 | 0.414 |
| PyTorch MLP | nutrients | 3 | 0.458 ± 0.008 | 0.465 ± 0.007 | 0.551 |
| HistGradientBoosting | nutrients | 3 | 0.523 ± 0.000 | 0.533 ± 0.002 | 0.626 |
| PyTorch fastText-style | text | 3 | 0.731 ± 0.005 | 0.730 ± 0.002 | 0.817 |
| TF-IDF + LogisticRegression | text | 1 | 0.731 | 0.735 | 0.812 |
| TF-IDF + LogisticRegression | text + nutrients | 1 | 0.738 | 0.737 | 0.815 |
| **PyTorch fusion** | **text + nutrients** | 3 | **0.752 ± 0.001** | **0.746 ± 0.001** | **0.835** |

![Confusion matrix of the PyTorch fusion model on the test set](reports/figures/confusion_group_1_torch_both.png)

Per-class test F1 of the fusion model ranges from 0.95 (beverages) to 0.58 (baby foods,
only 106 test products). Its probabilities are well calibrated: expected calibration
error 0.019 on the test set. Full tables: [`reports/results.md`](reports/results.md).

## Method and decisions

| Decision | Choice | Why |
|---|---|---|
| Reading the data | DuckDB on the 7.8 GB Parquet export | Reads only the needed columns and rows; the nested `nutriments` and `ingredients_text` lists are unpacked in SQL. Runs on a laptop. |
| Sample | Deterministic 1-in-4 sample by `hash(code)`, products with ingredients and a food group | 203k products train on a CPU in minutes, and the sample is reproducible without storing it. |
| Leakage | Categories, food-group tags, Nutri-Score and NOVA are **not** used as inputs | They are derived from the category, so they would leak the answer. |
| Split | 70 / 15 / 15, **grouped by brand** (`GroupShuffleSplit`) | One brand sells many near-identical products. A random split would put them on both sides and inflate the score. A unit test checks that no brand crosses splits. |
| Duplicates | Exact duplicates of (text, label) removed before the split (4,256 rows) | Same reason. |
| Metric | **Macro-F1**, plus accuracy | The classes are imbalanced (21 % sugary snacks, 0.5 % baby foods). Accuracy would hide failures on small classes. |
| Model selection | On validation only; the test set is scored once, at the end, for every run in the config | No tuning on test. |
| Seeds | 3 per random model, mean ± std | Shows whether a gap between models is larger than run-to-run noise. |

### The models

1. **Majority class.** Lower bound.
2. **HistGradientBoosting** on nutrients. Handles missing values natively.
3. **TF-IDF + LogisticRegression.** Character 2–4-grams (within words) of the name and
   ingredients, plus standardised nutrients with missing-value flags, in one
   scikit-learn `Pipeline`. Class-balanced weights.
4. **PyTorch fusion model** ([`src/foodcls/torch_model.py`](src/foodcls/torch_model.py)):
   - *Text branch:* words, word bigrams and character 3–5-grams are hashed into
     2¹⁹ buckets and averaged by an `nn.EmbeddingBag` (the fastText recipe). Hashing
     needs no vocabulary, and subwords cope with typos and with the 40+ languages
     in the data.
   - *Nutrient branch:* `log1p`, median imputation, standardisation and one
     missing-value flag per nutrient, then a 2-layer MLP.
   - *Fusion:* concatenation, dropout, linear classifier.
   - *Training:* a hand-written loop with class-weighted cross-entropy, **sparse
     gradients with `SparseAdam`** for the 33M-parameter embedding table and `AdamW`
     for the dense layers, early stopping on validation macro-F1 (patience 3) and
     restoring the best weights. Sparse updates cut an epoch from ~80 s to ~35 s on
     4 CPU threads.

The same architecture with one branch switched off gives the **ablation** rows
("nutrients", "text") in the table.

## Error analysis

I drew 50 random test errors of the fusion model (`group_1`) and labelled each one
by hand: [`reports/error_review_group_1.csv`](reports/error_review_group_1.csv).

| Verdict | Count | Example |
|---|---|---|
| Model error | 19 | "Hamburger" with 98 % beef predicted as a composite dish: the product name outweighed the ingredients. |
| Ambiguous | 19 | Potato pancakes: "cereals and potatoes" or "composite food"? Filled pasta, drinking yogurt, fish sticks with cheese. |
| Label noise | 8 | Sesame oil labelled as a cereal; water crackers labelled as a sugary snack; a dehydrated ready meal labelled as a sauce. |
| Bad input | 4 | The ingredients field holds the nutrition table or cooking instructions. |

**Only 19 of 50 errors (38 %) are clear model mistakes.** The rest come from the
labels or the definitions: mixed dishes sit on the border between "composite foods" and
their main ingredient, and the community labels contain mistakes. This also means the
test score understates how often the model is useful. 23 % of all test errors are made
with ≥ 90 % confidence, which is where label noise concentrates; sorting errors by
confidence is a cheap way to find products to fix in the database.

## Lessons learned

- **Trees still win on tabular data.** On nutrients alone, gradient boosting
  (0.706) beats the same-size PyTorch MLP (0.670) with far less effort.
- **The text carries the signal.** Adding nutrients to text helps, but text alone gets
  ~98 % of the final score.
- **A neural model is not automatically better.** The fusion model beats a well-built
  TF-IDF baseline by only +0.006 macro-F1 on test with 10 classes (0.842 vs 0.836)
  and +0.009 with 40 classes (0.746 vs 0.737): stable across seeds, but small.
  Without the baseline, that gap would be invisible.
- **Validation and test differ by about 0.01** for the PyTorch models and not for
  logistic regression. Early stopping on validation makes the validation score
  slightly optimistic; the test score is the one to quote.
- **Data quality caps the score.** Half of the "errors" reviewed are ambiguous or
  mislabelled products, so a better model alone will not reach 100 %.
- **Engineering details matter on a CPU.** Sparse embeddings halved training time;
  caching the hashed text between runs avoided recomputing features 9 times.

## Limitations

- The data is dominated by France and the United States (59 % of products) and by
  English and French text. Scores for other markets are probably lower; I have not
  measured them per country yet.
- Only products that already have a food group are used. Products without one may be
  harder (less complete data), so the test score may be optimistic for the products
  that most need a prediction.
- With 40 classes, three sub-groups are almost empty after filtering (fruit nectars,
  waters, fruit juices: fewer than 10 test products each, F1 between 0 and 0.14).
  They pull the 40-class macro-F1 down and their per-class scores are mostly noise.
  Why so few juices keep both an ingredient list and two food-group levels is
  still an open question.
- Alcoholic beverages have no second-level group in Open Food Facts, so the filter
  (two levels required) drops them.
- No hyperparameter search beyond a few manual trials; the numbers are a solid
  baseline, not a tuned state of the art. With 40 classes, several PyTorch runs
  were still improving when they hit the 15-epoch cap.
- I reviewed 50 errors once, alone. A second annotator would make the verdicts more
  reliable.

## Run it

```bash
git clone https://github.com/GustavoApellaniz/food-category-classifier.git
cd food-category-classifier
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or the CUDA build
pip install -e ".[dev]"

# 1. Download the Open Food Facts export (7.8 GB) and build the table (~10 s)
mkdir -p data/raw
curl -L -o data/raw/food.parquet \
  https://huggingface.co/datasets/openfoodfacts/product-database/resolve/main/food.parquet
python -m foodcls.prepare --raw data/raw/food.parquet

# 2. Run every experiment in configs/experiments.yaml (about 1.5 h per target on 2 CPU threads)
python -m foodcls.experiments --target group_1
python -m foodcls.experiments --target group_2

# 3. Tables, figures and the error sample
python -m foodcls.report
python -m foodcls.errors --target group_1

# Tests (use the 1,400-product sample in data/sample, no download needed)
pytest -q
```

## Project structure

```text
.
├── configs/experiments.yaml   # every run: models, inputs, seeds, hyperparameters
├── data/sample/               # 1,400-product sample for tests and CI
├── src/foodcls/
│   ├── data.py                # DuckDB extraction, cleaning, brand-grouped split
│   ├── prepare.py             # CLI: raw Parquet -> data/processed/products.parquet
│   ├── features.py            # scikit-learn baselines
│   ├── torch_model.py         # PyTorch dataset, model and training loop
│   ├── evaluate.py            # metrics, calibration, confusion matrix
│   ├── experiments.py         # runs the config, saves results and predictions
│   ├── report.py              # tables and figures
│   └── errors.py              # sample of errors for manual review
├── reports/                   # results, figures, training histories, error review
├── tests/                     # pytest: split without leakage, features, models
├── MODEL_CARD.md
└── .github/workflows/tests.yml
```

## Data and licence

Data: [Open Food Facts](https://world.openfoodfacts.org/data), via the
[Parquet export on Hugging Face](https://huggingface.co/datasets/openfoodfacts/product-database).
The database is available under the [Open Database Licence](https://opendatacommons.org/licenses/odbl/1-0/)
and its contents under the Database Contents Licence. The small sample in
`data/sample/` is an extract of that database and stays under the ODbL.
The code is under the MIT licence.

## Author

Gustavo Fraga Apellaniz · [Portfolio](https://gustavoapellaniz.github.io/Presentation_Page/) · [GitHub](https://github.com/GustavoApellaniz)
