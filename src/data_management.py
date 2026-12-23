"""Verify the original archive and retain one full image per capture name."""

import json
import re
from hashlib import file_digest, sha256
from pathlib import PurePosixPath
from zipfile import ZipFile

from PIL import Image

from src.machine_learning.predictive_analysis import _LABELS

_MAP_SHA256 = "3b4b253683c6911744959a3870a92509b1faa1ee34e9f8585e21d0fe6337a25b"
_ARCHIVE_SHA256 = "547ea190d5d159b2a2c28730ab4a518066ac43c293c718236199b542cd7043c2"


def _originals(names):
    sources, captures, copies = {}, {}, {}
    originals = set()
    for name in sorted(names):
        root, label, file = PurePosixPath(name).parts
        uid, capture = file.split("___", 1)
        if root != "cherry-leaves" or label not in _LABELS:
            raise ValueError(f"Unknown image class or folder in {name}")
        if sources.setdefault(uid, label) != label:
            raise ValueError(f"Conflicting source label in {name}")
        if re.search(r"_(flipLR|flipTB|180deg)\.JPG$", capture):
            continue
        if capture.endswith(" copy.JPG"):
            copies[name] = (capture.removesuffix(" copy.JPG") + ".JPG", label)
            continue
        if capture in captures or uid in originals:
            raise ValueError(f"Repeated original source or capture in {name}")
        originals.add(uid)
        captures[capture] = (name, label)
    for name, (capture, label) in copies.items():
        if capture not in captures or captures[capture][1] != label:
            raise ValueError(f"Missing or conflicting original for {name}")
    return [name for name, _ in captures.values()]


def _leaf_ids(names, mapping):
    groups = []
    for name in names:
        _, label, file = PurePosixPath(name).parts
        key = file.split("___", 1)[1].removesuffix(".JPG").lower()
        matches = mapping.get(key, [])
        expected = f"cherry_(including_sour)___{label}:::"
        if len(matches) != 1 or not matches[0].lower().startswith(expected):
            raise ValueError(f"Missing, ambiguous or mismatched leaf ID for {name}")
        # PlantVillage numbers are local to the class. Retain the full ID.
        groups.append(matches[0])
    return groups


def _dataset(path, map_path):
    with map_path.open("rb") as metadata:
        if file_digest(metadata, "sha256").hexdigest() != _MAP_SHA256:
            raise ValueError(
                f"Unexpected SHA-256 for {map_path}. See README for the map."
            )
        metadata.seek(0)
        mapping = json.load(metadata)
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != _ARCHIVE_SHA256:
            raise ValueError(
                f"Unexpected SHA-256 for {path}. See README for the archive."
            )
        with ZipFile(stream) as archive:
            names = _originals(archive.namelist())
            groups = _leaf_ids(names, mapping)
            images = []
            pixels = {}
            for name in names:
                with archive.open(name) as data, Image.open(data) as image:
                    rgb = image.convert("RGB")
                digest = sha256(rgb.tobytes()).digest()
                if digest in pixels:
                    raise ValueError(f"Duplicate pixels in {name} and {pixels[digest]}")
                pixels[digest] = name
                images.append(rgb)
            return images, [name.split("/")[1] for name in names], groups


import joblib


def load_pkl_file(file_path):
    return joblib.load(filename=file_path)
