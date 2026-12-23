import unittest

import numpy as np
from PIL import Image

from src.machine_learning.predictive_analysis import _features


class LeafChecks(unittest.TestCase):
    def test_corners_exclude_centre(self):
        original = Image.new("RGB", (128, 128))
        changed = original.copy()
        changed.paste("white", (32, 32, 96, 96))
        a, b = _features([original, changed], mode="corners")
        np.testing.assert_equal(a, b)
        a, b = _features([original, changed], mode="full")
        self.assertFalse(np.array_equal(a, b))
