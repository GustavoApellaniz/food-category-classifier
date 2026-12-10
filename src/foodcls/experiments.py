"""Run every experiment in configs/experiments.yaml and save the results.

Usage:
    python -m foodcls.experiments --config configs/experiments.yaml --target group_1
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from . import features
from .evaluate import expected_calibration_error, per_class_report, scores
from .torch_model import TorchConfig, TorchTrainer

REPORTS = Path("reports")


def _row(target, family, model, inputs, seed, val, test, seconds, n_params=None, epochs=None):
    return {
        "target": target, "family": family, "model": model, "inputs": inputs, "seed": seed,
        "val_macro_f1": val["macro_f1"], "val_accuracy": val["accuracy"],
        "test_macro_f1": test["macro_f1"], "test_accuracy": test["accuracy"],
        "train_seconds": round(seconds, 1), "n_params": n_params, "epochs": epochs,
    }


def _save_predictions(name: str, test: pd.DataFrame, target: str, pred, proba=None, classes=None):
    out = test[["code", "product_name", "ingredients", "brand", "country", target]].copy()
    out["pred"] = pred
    if proba is not None:
        out["confidence"] = proba.max(axis=1)
    out.to_parquet(REPORTS / "predictions" / f"{name}.parquet", index=False)


def run(config_path: str, target: str, threads: int) -> pd.DataFrame:
    cfg = yaml.safe_load(Path(config_path).read_text())
    df = pd.read_parquet(cfg["data"])
    train, val, test = (df[df.split == s] for s in ("train", "val", "test"))
    (REPORTS / "predictions").mkdir(parents=True, exist_ok=True)
    (REPORTS / "history").mkdir(parents=True, exist_ok=True)
    rows = []
    extras = {}

    for exp in cfg["sklearn"]:
        model, inputs = exp["model"], exp["inputs"]
        # Logistic regression (lbfgs) and the majority baseline are
        # deterministic: one run is enough. HGB is seeded.
        seeds = cfg["seeds"] if model == "hgb" else [0]
        for seed in seeds:
            print(f"[{target}] sklearn {model}/{inputs} seed {seed}", flush=True)
            start = time.time()
            pipe = features.build(model, inputs, seed).fit(train, train[target])
            seconds = time.time() - start
            v = scores(val[target], pipe.predict(val))
            pred = pipe.predict(test)
            t = scores(test[target], pred)
            rows.append(_row(target, "sklearn", model, inputs, seed, v, t, seconds))
            print("   ", v, flush=True)
            if model == "logreg" and inputs == "both":
                _save_predictions(f"{target}_logreg_both", test, target, pred)

    for exp in cfg["torch"]:
        for seed in cfg["seeds"]:
            tc = TorchConfig(**{**cfg["torch_defaults"], **exp, "seed": seed, "num_threads": threads})
            print(f"[{target}] torch {tc.inputs} seed {seed}", flush=True)
            start = time.time()
            trainer = TorchTrainer(tc).fit(train, train[target], val, val[target])
            seconds = time.time() - start
            v = scores(val[target], trainer.predict(val))
            proba = trainer.predict_proba(test)
            pred = trainer.classes_[proba.argmax(axis=1)]
            t = scores(test[target], pred)
            rows.append(_row(target, "torch", "fusion", tc.inputs, seed, v, t, seconds,
                             trainer.n_parameters(), len(trainer.history)))
            name = f"{target}_torch_{tc.inputs}_seed{seed}"
            (REPORTS / "history" / f"{name}.json").write_text(json.dumps(trainer.history, indent=1))
            if tc.inputs == "both" and seed == cfg["seeds"][0]:
                _save_predictions(f"{target}_torch_both", test, target, pred, proba, trainer.classes_)
                y_idx = np.searchsorted(trainer.classes_, test[target].to_numpy())
                extras["torch_both_test_ece"] = expected_calibration_error(proba, y_idx)
                extras["torch_both_per_class"] = per_class_report(
                    test[target], pred, list(trainer.classes_))
            print("   ", v, flush=True)

    result = pd.DataFrame(rows)
    result.to_csv(REPORTS / f"results_{target}.csv", index=False)
    (REPORTS / f"extras_{target}.json").write_text(json.dumps(extras, indent=1))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/experiments.yaml")
    parser.add_argument("--target", default="group_1")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    run(args.config, args.target, args.threads)


if __name__ == "__main__":
    main()
