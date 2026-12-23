import streamlit as st
from PIL import Image
import numpy as np
import pandas as pd

from src.machine_learning.predictive_analysis import (
                                                    load_model_and_predict,
                                                    resize_input_image,
                                                    plot_predictions_probabilities
                                                    )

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
    st.info(
        f"Upload new chery leaves and inspect if they are infected or not."
        )

    st.write(
        f"You can download a set of infected and healthy leaves for live prediction. "
        f"You can download the images from [here](https://www.kaggle.com/datasets/codeinstitute/cherry-leaves)."
        )

    st.write("---")

    images_buffer = st.file_uploader('Upload a clear picture of a cherry leaf. You may select more than one.',
                                        type='jpeg',accept_multiple_files=True)
   
    if images_buffer is not None:
        rows = []
        for image in images_buffer:

            img_pil = (Image.open(image))
            st.info(f"Cherry leaf Sample: **{image.name}**")
            img_array = np.array(img_pil)
            st.image(img_pil, caption=f"Image Size: {img_array.shape[1]}px width x {img_array.shape[0]}px height")

            version = 'v1'
            resized_img = resize_input_image(img=img_pil, version=version)
            pred_proba, pred_class = load_model_and_predict(resized_img, version=version)
            plot_predictions_probabilities(pred_proba, pred_class)

            rows.append({"File": image.name, "Prediction": pred_class})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True)
        st.download_button(
            "Download CSV", _report_csv(rows), "leaf-predictions.csv", "text/csv"
        )
