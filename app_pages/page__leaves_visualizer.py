import random
from pathlib import Path

import streamlit as st

from src.machine_learning.predictive_analysis import _LABELS


def page_leaves_visualizer_body():
    st.subheader("Compare the photos")
    st.write("Look at the backgrounds and lighting as well as the leaves.")
    st.caption(
        "These examples come from the original coursework. They may include "
        "rotations or flips and are not an independent test set."
    )
    root = Path(__file__).resolve().parents[1]
    samples = root / "inputs/cherryleaves_data/cherry-leaves/validation"
    label = st.selectbox("Show examples", list(_LABELS), format_func=_LABELS.get)
    if st.button("Create montage"):
        files = sorted((samples / label).glob("*.JPG"))
        if files:
            st.image(
                [str(p) for p in random.sample(files, min(12, len(files)))], width=144
            )
        else:
            st.warning("No example photos in this checkout.")

    charts = root / "outputs/v1"
    if st.checkbox("Show historical averages and variation"):
        for key, name in _LABELS.items():
            st.image(str(charts / f"avg_var_{key}.png"), caption=name)
    if st.checkbox("Show the historical difference between averages"):
        st.image(str(charts / "avg_diff.png"))
