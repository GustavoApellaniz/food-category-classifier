"""Draw a reproducible sample of test errors for manual review.

Usage:
    python -m foodcls.errors --target group_1 --n 50

Writes reports/error_review_<target>.csv with an empty ``verdict`` column.
Fill it in by hand with one of:
    model_error  the label is right and the model is wrong
    label_noise  the label in Open Food Facts is wrong or doubtful
    ambiguous    both answers are defensible (e.g. a ready meal vs. a sauce)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

REPORTS = Path("reports")


def sample_errors(target: str, n: int, seed: int = 0) -> pd.DataFrame:
    p = pd.read_parquet(REPORTS / "predictions" / f"{target}_torch_both.parquet")
    errors = p[p[target] != p["pred"]]
    out = errors.sample(min(n, len(errors)), random_state=seed).copy()
    out["ingredients"] = out["ingredients"].str.slice(0, 300)
    out["verdict"] = ""
    out["note"] = ""
    cols = ["code", "product_name", "brand", "country", target, "pred", "confidence",
            "ingredients", "verdict", "note"]
    return out[cols].rename(columns={target: "label"})


def confident_error_share(target: str, threshold: float = 0.9) -> float:
    """Share of errors where the model was at least 90 % sure.

    Confident errors are where label noise usually hides.
    """
    p = pd.read_parquet(REPORTS / "predictions" / f"{target}_torch_both.parquet")
    errors = p[p[target] != p["pred"]]
    return float((errors["confidence"] >= threshold).mean())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", default="group_1")
    parser.add_argument("--n", type=int, default=50)
    args = parser.parse_args()
    out = sample_errors(args.target, args.n)
    out.to_csv(REPORTS / f"error_review_{args.target}.csv", index=False)
    print(f"{len(out)} errors written; confident-error share "
          f"{confident_error_share(args.target):.2f}")


if __name__ == "__main__":
    main()
