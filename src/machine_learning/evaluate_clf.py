"""Estimate performance on other mapped leaves from the same dataset."""

from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


from src.machine_learning.predictive_analysis import _features

_SEED = 42
_DEMO = "full"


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


def _fit(images, labels, groups):
    labels, groups = np.asarray(labels), np.asarray(groups)
    folds, assignment = _folds(labels, groups)
    scores = {}
    for mode in ("mean", "corners", _DEMO):
        # Only fixed, per-image arithmetic is shared. Each fold fits its own scaler.
        transform = FunctionTransformer(_features, kw_args={"mode": mode})
        features = transform.fit_transform(images)
        scores[mode] = _evaluate(features, labels, groups, folds)
        if mode == _DEMO:
            pipeline = make_pipeline(transform, _classifier().fit(features, labels))
    report = {
        "seed": _SEED,
        "assignment": assignment,
        "classes": pipeline.classes_.tolist(),
        "images": dict(Counter(labels.tolist())),
        "leaves": dict(Counter(dict(zip(groups, labels, strict=True)).values())),
        "demo": _DEMO,
        "scores": scores,
    }
    return pipeline, report
