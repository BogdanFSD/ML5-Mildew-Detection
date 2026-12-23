from io import BytesIO

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from src.machine_learning.predictive_analysis import _LABELS, _model


def _read_image(data):
    with Image.open(BytesIO(data), formats=["JPEG", "PNG"]) as source:
        if source.width * source.height > 16_000_000 or getattr(
            source, "is_animated", False
        ):
            raise ValueError("Expected one still image up to 16 megapixels")
        return ImageOps.exif_transpose(source).convert("RGB")


def _report_csv(rows):
    frame = pd.DataFrame(rows)
    # Keep uploaded filenames as text when the CSV is opened in a spreadsheet.
    frame["File"] = frame["File"].map(
        lambda name: (
            "'" + name if name.lstrip().startswith(("=", "+", "-", "@")) else name
        )
    )
    return frame.to_csv(index=False).encode("utf-8")


def page_powdery_mildew_detector_body():
    model = _model()
    pipeline = model["pipeline"]
    st.subheader("Try a cherry leaf photo")
    st.warning(
        "Coursework demo only. Background and image compression may affect "
        "the result. The model always chooses one of two labels, even for "
        "unrelated photos. Scores are not diagnostic probabilities."
    )
    uploads = st.file_uploader(
        "JPEG or PNG, up to 16 megapixels each",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
    )
    rows = []
    for upload in uploads:
        try:
            image = _read_image(upload.getvalue())
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            st.error(
                f"{upload.name} could not be read. Use a still JPEG or PNG up to 16 megapixels."
            )
            continue
        scores = pipeline.predict_proba([image])[0]
        label = _LABELS[pipeline.classes_[scores.argmax()]]
        st.image(image, caption=upload.name, width=256)
        st.write(f"Predicted label: **{label}**")
        values = {
            _LABELS[key]: float(score) for key, score in zip(pipeline.classes_, scores)
        }
        st.bar_chart(pd.Series(values, name="Model score"), horizontal=True)
        rows.append({"File": upload.name, "Prediction": label, **values})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.download_button(
            "Download CSV", _report_csv(rows), "leaf-predictions.csv", "text/csv"
        )
