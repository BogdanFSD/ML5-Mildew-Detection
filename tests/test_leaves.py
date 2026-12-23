import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from streamlit.testing.v1 import AppTest

from src.data_management import _leaf_ids, _originals
from src.machine_learning.evaluate_clf import _folds, _scores
from src.machine_learning.predictive_analysis import _LABELS, _features, _model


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

    def test_dashboard_and_upload_report(self):
        app = AppTest.from_file(str(Path("app.py").resolve()), default_timeout=60).run()
        self.assertFalse(app.exception)
        for page in app.radio[0].options[1:]:
            app.radio[0].set_value(page).run()
            self.assertFalse(app.exception)
            if app.checkbox:
                for widget in app.checkbox:
                    widget.check()
                app.button[0].click().run()
                self.assertFalse(app.exception)
        assessment = _model()["report"]
        self.assertEqual(len(assessment["assignment"]), 170)
        self.assertIn(
            f"{assessment['scores']['full']['balanced_accuracy']:.2%}",
            app.table[0].value.to_string(),
        )
        np.testing.assert_equal(
            app.table[1].value.to_numpy(), assessment["scores"]["full"]["confusion"]
        )

        app.radio[0].set_value("Powdery Mildew detector").run()
        files = [("broken.jpg", b"bad", "image/jpeg")]
        app.file_uploader[0].set_value(files).run()
        self.assertFalse(app.download_button)
        photo = next(
            Path("inputs/cherryleaves_data/cherry-leaves/validation").rglob("*.JPG")
        )
        files.append(("original.jpg", photo.read_bytes(), "image/jpeg"))
        for mode in ("L", "RGBA"):
            data = BytesIO()
            Image.new(mode, (25, 30)).save(data, "PNG")
            files.append((f"={mode}.png", data.getvalue(), "image/png"))
        with patch.object(st, "download_button", wraps=st.download_button) as download:
            app.file_uploader[0].set_value(files).run()
        self.assertFalse(app.exception)
        self.assertIn("broken.jpg", app.error[0].value)
        exported = pd.read_csv(BytesIO(download.call_args.args[1]))
        self.assertEqual(
            exported["File"].tolist(), ["original.jpg", "'=L.png", "'=RGBA.png"]
        )
        pipeline = _model()["pipeline"]
        with Image.open(photo) as image:
            expected = pipeline.predict_proba([image])[0]
        np.testing.assert_allclose(exported.iloc[0, 2:].astype(float), expected)
        self.assertEqual(
            exported.loc[0, "Prediction"], _LABELS[pipeline.classes_[expected.argmax()]]
        )
        self.assertEqual(
            exported["Prediction"].tolist(),
            app.dataframe[0].value["Prediction"].tolist(),
        )
