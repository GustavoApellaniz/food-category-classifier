# Model card: PyTorch fusion classifier (food group)

## Model

- **Type:** fastText-style text classifier (hashed words, word bigrams and character
  3–5-grams averaged by `nn.EmbeddingBag`, 2¹⁹ buckets × 64 dimensions) fused with a
  2-layer MLP on 8 nutrients and their missing-value flags. About 33.6M parameters, almost
  all in the embedding table.
- **Training:** class-weighted cross-entropy, SparseAdam (embeddings) + AdamW (dense
  layers), learning rate 0.003, batch 256, early stopping on validation macro-F1
  (patience 3, at most 15 epochs). CPU only.
- **Code:** `src/foodcls/torch_model.py`; settings in `configs/experiments.yaml`.

## Intended use

Suggest a food group for a packaged food product from its label (name, ingredient list,
nutrition table), for example to flag uncategorised or miscategorised products in a
collaborative database for **human review**.

**Not intended for:** dietary, medical or allergen decisions, or regulatory labelling.
The model has never seen allergen information as a target and must not be used to
judge whether a product is safe for anyone.

## Data

203k products from the Open Food Facts Parquet export (deterministic 1-in-4 sample of
products with an ingredient list and two food-group levels). 70 / 15 / 15 split grouped
by brand. Labels are community-entered food groups (Open Food Facts taxonomy based on the
French PNNS groups). Licence: ODbL / Database Contents Licence.

## Performance (test set, unseen brands, 3 seeds)

| Target | Macro-F1 | Accuracy |
|---|---|---|
| 10 food groups (`group_1`) | 0.842 ± 0.001 | 0.890 |
| 40 food sub-groups (`group_2`) | 0.746 ± 0.001 | 0.835 |

Calibration: expected calibration error 0.019 (`group_1`) and 0.039 (`group_2`). Weakest class: baby foods
and milks (F1 0.58, 106 test products). Strongest: beverages (F1 0.95).

## Known limitations and biases

- 59 % of products come from France and the United States; English and French text
  dominate. Expect lower quality on other markets and languages.
- Mixed dishes (ready meals, filled pasta, fish sticks with cheese) are ambiguous by
  definition and account for many errors.
- Training labels contain errors: in a manual review of 50 test errors, 8 were
  mislabelled products and 4 had a garbage ingredient field.
- The product name has a strong influence: a product called "Hamburger" with 98 % beef
  was classified as a composite dish.
