"""scikit-learn baselines.

Three inputs are compared in the ablation:
- "nutrients": the nutrition table only;
- "text": product name + ingredients only;
- "both": text and nutrients together.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import NUTRIENT_COLUMNS


def _numeric() -> Pipeline:
    # add_indicator keeps the information "this value was missing".
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler())


def _text(max_features: int) -> TfidfVectorizer:
    # Character n-grams within word boundaries cope with typos and with the
    # many languages in Open Food Facts better than whole words do.
    return TfidfVectorizer(
        analyzer="char_wb", ngram_range=(2, 4), max_features=max_features,
        min_df=3, sublinear_tf=True, dtype="float32",
    )


def build(model: str, inputs: str, seed: int, max_features: int = 200_000) -> Pipeline:
    if model == "majority":
        return make_pipeline(DummyClassifier(strategy="most_frequent"))

    if model == "hgb":
        if inputs != "nutrients":
            raise ValueError("hgb is only used on the nutrition table")
        # HistGradientBoosting handles missing values natively.
        pre = ColumnTransformer([("num", "passthrough", NUTRIENT_COLUMNS)])
        clf = HistGradientBoostingClassifier(
            max_iter=300, learning_rate=0.1, class_weight="balanced",
            early_stopping=True, random_state=seed,
        )
        return Pipeline([("pre", pre), ("clf", clf)])

    if model == "logreg":
        parts = []
        if inputs in ("text", "both"):
            parts.append(("text", _text(max_features), "text"))
        if inputs in ("nutrients", "both"):
            parts.append(("num", _numeric(), NUTRIENT_COLUMNS))
        pre = ColumnTransformer(parts)
        clf = LogisticRegression(
            C=4.0, max_iter=300, class_weight="balanced", random_state=seed,
        )
        return Pipeline([("pre", pre), ("clf", clf)])

    raise ValueError(f"unknown model {model!r}")
