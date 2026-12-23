"""Shared preprocessing for the fitted pipeline and the Streamlit app."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

_ARTIFACT = Path(__file__).resolve().parents[2] / "outputs" / "leaf_model.joblib"
_LABELS = {"healthy": "Healthy", "powdery_mildew": "Powdery mildew"}


def _features(images, *, mode):
    return np.stack([_describe(image, mode) for image in images])


def _describe(image, mode):
    resized = image.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
    rgb = np.asarray(resized, dtype=np.float32)
    if mode == "corners":
        # Four 16x16 corners. Compute each separately to avoid artificial seams.
        return np.mean(
            [
                _statistics(rgb[row, col])
                for row in (slice(16), slice(-16, None))
                for col in (slice(16), slice(-16, None))
            ],
            axis=0,
        )
    if mode == "full":
        return _statistics(rgb)
    if mode == "mean":
        return rgb.mean(axis=(0, 1))
    raise ValueError(f"Unknown image feature mode {mode!r}")


def _statistics(rgb):
    resized = Image.fromarray(rgb.astype(np.uint8))
    mean = rgb.mean(axis=(0, 1))

    # Channel variation and detail at two spatial scales.
    stats = [mean, rgb.std(axis=(0, 1))]
    for radius in (1, 3):
        blurred = resized.filter(ImageFilter.GaussianBlur(radius))
        detail = np.abs(rgb - np.asarray(blurred))
        stats.extend([detail.mean(axis=(0, 1)), detail.std(axis=(0, 1))])
    return np.concatenate(stats)


def plot_predictions_probabilities(pred_proba, pred_class):
    """
    Plot prediction probability results
    """

    import pandas as pd
    import plotly.express as px
    import streamlit as st

    prob_per_class = pd.DataFrame(
        data=[0, 0],
        index={'Healthy': 0, 'Infected': 1}.keys(),
        columns=['Probability']
    )
    prob_per_class.loc[pred_class] = pred_proba
    for x in prob_per_class.index.to_list():
        if x not in pred_class:
            prob_per_class.loc[x] = 1 - pred_proba
    prob_per_class = prob_per_class.round(3)
    prob_per_class['Diagnostic'] = prob_per_class.index

    fig = px.bar(
        prob_per_class,
        x='Diagnostic',
        y=prob_per_class['Probability'],
        range_y=[0, 1],
        width=600, height=300, template='seaborn')
    st.plotly_chart(fig)


def resize_input_image(img, version):
    """
    Reshape image to average image size
    """
    from src.data_management import load_pkl_file

    image_shape = load_pkl_file(file_path=f"outputs/{version}/image_shape.pkl")
    img_resized = img.resize((image_shape[1], image_shape[0]), Image.Resampling.LANCZOS)
    my_image = np.expand_dims(img_resized, axis=0)/255

    return my_image


def load_model_and_predict(my_image, version):
    """
    Load and perform ML prediction over live images
    """

    from tensorflow.keras.models import load_model

    model = load_model(f"outputs/{version}/mildew_detection.h5")

    pred_proba = model.predict(my_image)[0, 0]

    target_map = {v: k for k, v in {'Healthy': 0, 'Infected': 1}.items()}
    pred_class = target_map[pred_proba > 0.5]
    if pred_class == target_map[0]:
        pred_proba = 1 - pred_proba

    return pred_proba, pred_class
