import streamlit as st


def page_ml_performance_metrics():
    st.subheader("Historical CNN evaluation")
    st.warning("The archived CNN experiments may share related photos across splits. "
               "Their scores cannot establish performance on new leaves.")
    st.image("outputs/v1/model_big_plot.png", caption="Original whole-image CNN")
