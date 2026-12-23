import streamlit as st


def page_project_hypothesis_body():
    st.subheader("What does the classifier learn?")
    st.write(
        "The first experiment compares average colour with colour and texture. "
        "Each photo is resized to 128 × 128 pixels. The model measures channel "
        "variation and the detail lost at two levels of blur."
    )
    st.write(
        "The second experiment keeps just four 16 × 16 corners. Strong performance "
        "here suggests the collection setup may help predict the label. Some corners "
        "may contain leaf pixels. This check cannot tell us exactly what the "
        "full model uses."
    )
    st.write(
        "To test performance outside this collection, we would need independent "
        "labelled photos from other locations, cameras and lighting conditions."
    )
    with st.expander("Original coursework"):
        st.write(
            "The archived notebooks compared sigmoid and softmax CNNs and explored "
            "cropped images. Related images could appear in separate splits. Those "
            "figures are historical and cannot be compared directly to this evaluation."
        )
