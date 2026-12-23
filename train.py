"""Train the demo from the cherry-leaves zip and PlantVillage leaf map."""

import argparse
import json
from pathlib import Path

import joblib
import numpy
import PIL
import sklearn

from src.data_management import _ARCHIVE_SHA256, _MAP_SHA256, _dataset
from src.machine_learning.evaluate_clf import _fit
from src.machine_learning.predictive_analysis import _ARTIFACT


def _train(path, map_path):
    pipeline, report = _fit(*_dataset(path, map_path))
    report.update(archive_sha256=_ARCHIVE_SHA256, map_sha256=_MAP_SHA256)
    artifact = {
        "pipeline": pipeline,
        "report": report,
        "sklearn": sklearn.__version__,
        "numpy": numpy.__version__,
        "pillow": PIL.__version__,
        "joblib": joblib.__version__,
    }
    temporary = _ARTIFACT.with_suffix(".tmp")
    joblib.dump(artifact, temporary, compress=3)
    temporary.replace(_ARTIFACT)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("leaf_map", type=Path)
    args = parser.parse_args()
    _train(args.archive, args.leaf_map)
