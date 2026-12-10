"""Build the modelling table from the Open Food Facts Parquet export.

The raw file has ~4.8 million products and nested columns. DuckDB reads only the
columns and rows we need, so the extraction runs on a laptop without loading
the whole file into memory.
"""

from __future__ import annotations

import re
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

HF_URL = (
    "https://huggingface.co/datasets/openfoodfacts/product-database/"
    "resolve/main/food.parquet"
)

# Nutrients per 100 g used as numeric features. Anything that is derived from
# the category (Nutri-Score, NOVA, food groups, categories) is deliberately
# left out to avoid label leakage.
NUTRIENTS = [
    "energy-kcal",
    "fat",
    "saturated-fat",
    "carbohydrates",
    "sugars",
    "fiber",
    "proteins",
    "salt",
]

_TAG_RE = re.compile(r"<[^>]+>")
_SPACE_RE = re.compile(r"\s+")


def nutrient_column(name: str) -> str:
    return "n_" + name.replace("-", "_")


NUTRIENT_COLUMNS = [nutrient_column(n) for n in NUTRIENTS]


def _extraction_sql(parquet: str, sample_modulo: int) -> str:
    nutrient_selects = ",\n".join(
        f"list_extract(list_transform(list_filter(nutriments, lambda x: x.name = '{n}'),"
        f" lambda x: x.\"100g\"), 1) AS {nutrient_column(n)}"
        for n in NUTRIENTS
    )
    return f"""
    WITH base AS (
        SELECT
            code,
            list_extract(list_transform(list_filter(product_name, lambda x: x.lang = 'main'), lambda x: x.text), 1)
                AS product_name,
            list_extract(list_transform(list_filter(ingredients_text, lambda x: x.lang = 'main'), lambda x: x.text), 1)
                AS ingredients,
            lang,
            coalesce(brands_tags[1], '') AS brand,
            coalesce(countries_tags[1], '') AS country,
            food_groups_tags[1] AS group_1,
            food_groups_tags[2] AS group_2,
            {nutrient_selects}
        FROM read_parquet('{parquet}')
        WHERE len(food_groups_tags) >= 2
          AND (obsolete IS NULL OR NOT obsolete)
          AND hash(code) % {sample_modulo} = 0
    )
    SELECT * FROM base
    WHERE ingredients IS NOT NULL AND length(trim(ingredients)) >= 3
    """


def clean_text(text: str | None) -> str:
    if not isinstance(text, str) or not text:
        return ""
    text = _TAG_RE.sub(" ", text)
    return _SPACE_RE.sub(" ", text).strip()


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["product_name"] = df["product_name"].astype(object).map(clean_text)
    df["ingredients"] = df["ingredients"].astype(object).map(clean_text)
    df["text"] = (df["product_name"] + " | " + df["ingredients"]).str.lower()
    for col in NUTRIENT_COLUMNS:
        values = pd.to_numeric(df[col], errors="coerce")
        # Values outside a physical range are data entry errors: treat as missing.
        upper = 900.0 if col == "n_energy_kcal" else 100.0
        values = values.where((values >= 0) & (values <= upper))
        df[col] = values.astype("float32")
    # Products without a brand get their own group so that they never
    # all land on the same side of the split.
    df["brand_group"] = np.where(df["brand"] == "", "nobrand:" + df["code"], df["brand"])
    before = len(df)
    df = df.drop_duplicates(subset=["text", "group_2"]).reset_index(drop=True)
    df.attrs["dropped_duplicates"] = before - len(df)
    for col in ["group_1", "group_2"]:
        df[col] = df[col].str.removeprefix("en:")
    return df


def extract(parquet: str | Path, sample_modulo: int = 4, threads: int = 4) -> pd.DataFrame:
    con = duckdb.connect()
    con.execute(f"SET threads={threads}")
    raw = con.sql(_extraction_sql(str(parquet), sample_modulo)).df()
    return clean(raw)


def group_split(
    df: pd.DataFrame, seed: int = 42, val_size: float = 0.15, test_size: float = 0.15
) -> pd.Series:
    """Return a 'train' / 'val' / 'test' label per row, grouped by brand.

    The same brand never appears in two sets, so near-identical products from
    one brand cannot inflate the test score.
    """
    groups = df["brand_group"].to_numpy()
    idx = np.arange(len(df))
    outer = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    trainval_idx, test_idx = next(outer.split(idx, groups=groups))
    inner = GroupShuffleSplit(
        n_splits=1, test_size=val_size / (1 - test_size), random_state=seed
    )
    tr, va = next(inner.split(trainval_idx, groups=groups[trainval_idx]))
    split = np.empty(len(df), dtype=object)
    split[trainval_idx[tr]] = "train"
    split[trainval_idx[va]] = "val"
    split[test_idx] = "test"
    return pd.Series(split, index=df.index, name="split")


def load(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(path)
