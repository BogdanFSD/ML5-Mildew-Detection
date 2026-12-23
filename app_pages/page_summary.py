import streamlit as st

from src.machine_learning.predictive_analysis import _model


def page_summary_body():
    report = _model()["report"]
    st.subheader("Can image texture distinguish the two labels?")
    st.write(
        "This coursework demo compares healthy and powdery mildew labels "
        "in the [cherry leaf dataset](https://www.kaggle.com/datasets/codeinstitute/cherry-leaves)."
    )
    left, right = st.columns(2)
    left.metric("Original photos", f"{sum(report['images'].values()):,}")
    right.metric("Mapped leaves", sum(report["leaves"].values()))
    corners = report["scores"]["corners"]["balanced_accuracy"]
    st.warning(
        f"A model using just the four corners scored {corners:.1%} balanced accuracy. "
        "The setting of the photo may give away the label. "
        "This demo has not been validated on orchard photos."
    )
    st.write(
        "Compare sample images, try a photo or download results as a CSV. "
        "Open ML Performance Metrics to see which mistakes the model made."
    )
