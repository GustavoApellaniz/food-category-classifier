import numpy as np
import pandas as pd

from foodcls.data import NUTRIENT_COLUMNS, clean, clean_text, group_split


def test_clean_text_strips_html_and_spaces():
    assert clean_text('<span class="allergen">MILK</span>,  sugar\r\n') == "MILK , sugar"
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""


def test_split_never_shares_a_brand(sample):
    split = group_split(sample, seed=0)
    brands = {s: set(sample.loc[split == s, "brand_group"]) for s in ("train", "val", "test")}
    assert not brands["train"] & brands["val"]
    assert not brands["train"] & brands["test"]
    assert not brands["val"] & brands["test"]


def test_split_sizes_are_roughly_70_15_15(sample):
    shares = group_split(sample, seed=0).value_counts(normalize=True)
    assert 0.6 < shares["train"] < 0.8
    assert 0.08 < shares["test"] < 0.22


def test_no_leaky_columns_in_features():
    leaky = ("category", "categories", "food_group", "nutriscore", "nova", "pnns")
    assert not any(any(word in c for word in leaky) for c in NUTRIENT_COLUMNS)


def test_clean_removes_impossible_values_and_duplicates():
    row = {"code": "1", "product_name": "Jus", "ingredients": "orange", "lang": "fr",
           "brand": "", "country": "en:france", "group_1": "en:beverages",
           "group_2": "en:fruit-juices", **{c: 1.0 for c in NUTRIENT_COLUMNS}}
    bad = dict(row, code="2", n_sugars=250.0)
    df = clean(pd.DataFrame([row, row, bad]))
    assert len(df) == 1  # exact duplicate text + label dropped
    assert df["group_1"].iloc[0] == "beverages"
    assert df["brand_group"].iloc[0] == "nobrand:1"
    assert np.isfinite(df["n_sugars"]).all()
