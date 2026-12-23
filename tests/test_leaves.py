import unittest

import numpy as np
from PIL import Image

from src.data_management import _leaf_ids, _originals
from src.machine_learning.evaluate_clf import _folds, _scores
from src.machine_learning.predictive_analysis import _features


class LeafChecks(unittest.TestCase):
    def test_related_images(self):
        image = "cherry-leaves/healthy/a___JR_HL 9707.JPG"
        copy = image.replace("a___", "b___").replace(".JPG", " copy.JPG")
        rotated = image.replace(".JPG", "_180deg.JPG")
        self.assertEqual(_originals([copy, image, rotated]), [image])
        with self.assertRaisesRegex(ValueError, "copy.JPG"):
            _originals([image, copy.replace("healthy", "powdery_mildew")])
        leaf = "Cherry_(including_sour)___healthy:::77.0"
        self.assertEqual(_leaf_ids([image], {"jr_hl 9707": [leaf]}), [leaf])
        for bad in [[], [leaf, leaf], [leaf.replace("healthy", "Powdery_mildew")]]:
            with self.assertRaisesRegex(ValueError, "9707"):
                _leaf_ids([image], {"jr_hl 9707": bad})

    def test_split_by_leaf_and_weight(self):
        labels = ["a"] * 10 + ["b"] * 10
        groups = [i // 2 for i in range(20)]
        folds, assignment = _folds(labels, groups)
        self.assertEqual(len(assignment), 10)
        for i in range(5):
            self.assertEqual(folds[::2].tolist().count(i), 2)
            self.assertEqual(set(np.array(labels)[folds == i]), {"a", "b"})
        np.testing.assert_equal(folds[::2], folds[1::2])
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            _folds(["a", "b"], [1, 1])
        result = _scores(["a", "a", "a", "b"], ["a", "a", "b", "b"], [1, 1, 2, 3])
        self.assertAlmostEqual(result["balanced_accuracy"], 5 / 6)
        self.assertAlmostEqual(result["leaf_balanced_accuracy"], 0.75)

    def test_corners_exclude_centre(self):
        original = Image.new("RGB", (128, 128))
        changed = original.copy()
        changed.paste("white", (32, 32, 96, 96))
        a, b = _features([original, changed], mode="corners")
        np.testing.assert_equal(a, b)
        a, b = _features([original, changed], mode="full")
        self.assertFalse(np.array_equal(a, b))
