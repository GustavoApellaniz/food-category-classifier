import numpy as np
import torch

from foodcls import features
from foodcls.evaluate import expected_calibration_error, scores
from foodcls.torch_model import (FusionClassifier, NutrientScaler, TorchConfig,
                                 TorchTrainer, collate, text_to_ids)


def test_text_ids_are_stable_and_in_range():
    a = text_to_ids("lait entier | lait, sel", 1024)
    b = text_to_ids("lait entier | lait, sel", 1024)
    assert np.array_equal(a, b)
    assert a.min() >= 0 and a.max() < 1024
    assert len(text_to_ids("", 1024)) == 1


def test_nutrient_scaler_adds_missing_flags(sample):
    train = sample[sample.split == "train"]
    x = NutrientScaler().fit(train).transform(sample)
    assert x.shape == (len(sample), 16)
    assert np.isfinite(x).all()


def test_fusion_forward_shapes():
    cfg = TorchConfig(buckets=128, emb_dim=8, hidden=8)
    model = FusionClassifier(n_classes=5, n_nutrient_features=16, cfg=cfg)
    batch = [(np.array([1, 2, 3]), np.zeros(16, np.float32), 0),
             (np.array([4]), np.ones(16, np.float32), 3)]
    ids, offsets, nut, y = collate(batch)
    assert model(ids, offsets, nut).shape == (2, 5)


def test_torch_trainer_learns_on_sample(sample):
    train, val = sample[sample.split == "train"], sample[sample.split == "val"]
    cfg = TorchConfig(buckets=2**14, emb_dim=16, max_epochs=4, patience=4, seed=0, num_threads=1)
    trainer = TorchTrainer(cfg).fit(train, train.group_1, val, val.group_1)
    majority = val.group_1.value_counts(normalize=True).iloc[0]
    assert scores(val.group_1, trainer.predict(val))["accuracy"] > majority


def test_sklearn_baseline_beats_majority(sample):
    train, val = sample[sample.split == "train"], sample[sample.split == "val"]
    pipe = features.build("logreg", "both", seed=0, max_features=5000).fit(train, train.group_1)
    dummy = features.build("majority", "both", seed=0).fit(train, train.group_1)
    assert scores(val.group_1, pipe.predict(val))["macro_f1"] > scores(
        val.group_1, dummy.predict(val))["macro_f1"]


def test_ece_is_zero_for_perfect_confident_predictions():
    probs = np.eye(3)[[0, 1, 2, 1]]
    assert expected_calibration_error(probs, np.array([0, 1, 2, 1])) == 0.0
