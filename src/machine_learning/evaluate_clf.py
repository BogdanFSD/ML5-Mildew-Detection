"""Estimate performance on other mapped leaves from the same dataset."""

from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


_SEED = 42


def _folds(labels, groups):
    leaves = {}
    for group, label in zip(groups, labels, strict=True):
        if leaves.setdefault(group, label) != label:
            raise ValueError(f"Conflicting labels for leaf {group}")
    keys = sorted(leaves)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=_SEED)
    assignment = {}
    for fold, (_, held) in enumerate(splitter.split(keys, [leaves[k] for k in keys])):
        for index in held:
            assignment[keys[index]] = fold
    return np.array([assignment[g] for g in groups]), assignment


def _classifier():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500))


def _evaluate(features, labels, groups, folds):
    predictions = np.empty_like(labels)
    seen = np.zeros(len(labels), dtype=int)
    results = []
    for fold in np.unique(folds):
        held = folds == fold
        if set(groups[held]) & set(groups[~held]):
            raise ValueError(f"Leaf shared across fold {fold}")
        model = _classifier().fit(features[~held], labels[~held])
        predictions[held] = model.predict(features[held])
        seen[held] += 1
        results.append(
            {
                "images": int(held.sum()),
                "leaves": len(set(groups[held])),
                "balanced_accuracy": float(
                    balanced_accuracy_score(labels[held], predictions[held])
                ),
            }
        )
    if not np.all(seen == 1):
        raise ValueError("Each image must receive one out-of-fold prediction")
    scores = _scores(labels, predictions, groups)
    scores["folds"] = results
    scores["mean_fold_balanced_accuracy"] = float(
        np.mean([r["balanced_accuracy"] for r in results])
    )
    return scores


def _scores(labels, predictions, groups):
    counts = Counter(groups)
    weights = [1 / counts[group] for group in groups]
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "leaf_balanced_accuracy": float(
            balanced_accuracy_score(labels, predictions, sample_weight=weights)
        ),
        "confusion": confusion_matrix(
            labels, predictions, labels=np.unique(labels)
        ).tolist(),
    }
