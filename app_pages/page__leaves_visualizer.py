import random
from pathlib import Path

import streamlit as st
import matplotlib.pyplot as plt

from src.machine_learning.predictive_analysis import _LABELS


def page_leaves_visualizer_body():
    st.write("### Leaves Visualizer")
    st.info(
        f"* The client is interested in having a study that visually "
        f"differentiates a cherry leaf affected by powdery mildew from a healthy one.")
    
    version = 'v1'
    if st.checkbox("Difference between average and variability image"):
      
      avg_powdery_mildew = plt.imread(f"outputs/{version}/avg_var_powdery_mildew.png")
      avg_healthy = plt.imread(f"outputs/{version}/avg_var_healthy.png")

      st.warning(
        f"* We notice the average and variability images did not show "
        f"patterns where we could intuitively differentiate one from another. " 
        f"However, a small difference in the colour pigment of the average images is seen for both labels.")

      st.image(avg_powdery_mildew, caption='Infected leaf - Average and Variability')
      st.image(avg_healthy, caption='Healthy leaf - Average and Variability')
      st.write("---")

    if st.checkbox("Differences between average parasitised and average healthy leaves"):
          diff_between_avgs = plt.imread(f"outputs/{version}/avg_diff.png")

          st.warning(
            f"* We notice this study didn't show "
            f"patterns where we could intuitively differentiate one from another.")
          st.image(diff_between_avgs, caption='Difference between average images')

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
