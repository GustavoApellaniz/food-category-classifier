"""Turn saved results into the tables and figures used in the README.

Usage:
    python -m foodcls.report
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .data import NUTRIENT_COLUMNS
from .evaluate import plot_confusion

REPORTS = Path("reports")
FIG = REPORTS / "figures"


def summary_table(target: str) -> pd.DataFrame:
    df = pd.read_csv(REPORTS / f"results_{target}.csv")
    g = df.groupby(["family", "model", "inputs"], sort=False)
    out = g.agg(
        runs=("seed", "count"),
        val_macro_f1=("val_macro_f1", "mean"),
        val_macro_f1_std=("val_macro_f1", "std"),
        test_macro_f1=("test_macro_f1", "mean"),
        test_macro_f1_std=("test_macro_f1", "std"),
        test_accuracy=("test_accuracy", "mean"),
        train_seconds=("train_seconds", "mean"),
    ).reset_index()
    return out


def to_markdown(t: pd.DataFrame) -> str:
    def pm(m, s):
        return f"{m:.3f}" if pd.isna(s) else f"{m:.3f} ± {s:.3f}"

    lines = ["| Model | Inputs | Runs | Val macro-F1 | Test macro-F1 | Test accuracy | Train time (s) |",
             "|---|---|---|---|---|---|---|"]
    names = {"majority": "Majority class", "hgb": "HistGradientBoosting",
             "logreg": "TF-IDF + LogisticRegression", "fusion": "PyTorch fusion (ours)"}
    for r in t.itertuples():
        name = names[r.model] if not (r.model == "logreg" and r.inputs == "nutrients") else "LogisticRegression"
        lines.append(
            f"| {name} | {r.inputs} | {r.runs} | {pm(r.val_macro_f1, r.val_macro_f1_std)} | "
            f"{pm(r.test_macro_f1, r.test_macro_f1_std)} | {r.test_accuracy:.3f} | {r.train_seconds:.0f} |")
    return "\n".join(lines)


def eda(products: Path) -> dict:
    df = pd.read_parquet(products)
    stats = {
        "rows": len(df),
        "splits": df["split"].value_counts().to_dict(),
        "brands": int(df["brand_group"].nunique()),
        "group_1_classes": int(df["group_1"].nunique()),
        "group_2_classes": int(df["group_2"].nunique()),
        "missing_share": df[NUTRIENT_COLUMNS].isna().mean().round(3).to_dict(),
        "top_languages": df["lang"].value_counts(normalize=True).head(6).round(3).to_dict(),
        "top_countries": df["country"].value_counts(normalize=True).head(6).round(3).to_dict(),
    }
    counts = df["group_1"].value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(counts.index, counts.values, color="#3b6ea5")
    ax.set_xlabel("Products")
    ax.set_title("Class balance (food group, level 1)")
    fig.tight_layout()
    fig.savefig(FIG / "class_balance.png", dpi=130)
    plt.close(fig)
    return stats


def learning_curve(target: str) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for inputs in ("nutrients", "text", "both"):
        path = REPORTS / "history" / f"{target}_torch_{inputs}_seed0.json"
        if path.exists():
            h = json.loads(path.read_text())
            ax.plot([e["epoch"] for e in h], [e["val_macro_f1"] for e in h], marker="o", label=inputs)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation macro-F1")
    ax.set_title(f"PyTorch model, {target}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / f"learning_curve_{target}.png", dpi=130)
    plt.close(fig)


def confusion(target: str) -> None:
    for name in ("torch_both", "logreg_both"):
        path = REPORTS / "predictions" / f"{target}_{name}.parquet"
        if path.exists():
            p = pd.read_parquet(path)
            labels = sorted(p[target].unique())
            plot_confusion(p[target], p["pred"], labels, FIG / f"confusion_{target}_{name}.png",
                           f"{name.replace('_', ' ')} on test ({target})")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    out = {"eda": eda(Path("data/processed/products.parquet"))}
    md = []
    for target in ("group_1", "group_2"):
        if not (REPORTS / f"results_{target}.csv").exists():
            continue
        t = summary_table(target)
        t.to_csv(REPORTS / f"summary_{target}.csv", index=False)
        md += [f"### {target}", "", to_markdown(t), ""]
        learning_curve(target)
        confusion(target)
    (REPORTS / "results.md").write_text("\n".join(md))
    (REPORTS / "eda.json").write_text(json.dumps(out, indent=1))
    print("\n".join(md))


if __name__ == "__main__":
    main()
