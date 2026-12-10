"""Build data/processed/products.parquet from the raw Open Food Facts export.

Usage:
    python -m foodcls.prepare --raw data/raw/food.parquet
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .data import extract, group_split


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", default="data/raw/food.parquet")
    parser.add_argument("--out", default="data/processed/products.parquet")
    parser.add_argument("--sample-modulo", type=int, default=4,
                        help="keep products where hash(code) %% N == 0 (4 = about a quarter)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = extract(args.raw, sample_modulo=args.sample_modulo)
    df["split"] = group_split(df, seed=args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"{len(df)} products ({df.attrs.get('dropped_duplicates', 0)} duplicates dropped)")
    print(df["split"].value_counts().to_string())


if __name__ == "__main__":
    main()
