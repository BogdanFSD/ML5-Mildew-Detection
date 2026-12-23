import pandas as pd
import streamlit as st

from src.machine_learning.predictive_analysis import _LABELS, _model


def page_ml_performance_metrics():
    report = _model()["report"]
    scores = report["scores"]
    demo = scores[report["demo"]]
    st.subheader("How well does the model recognise other leaves?")
    st.write(
        "In each of five rounds, the model was tested on photos of leaves excluded "
        "from that round's training. Every photo was scored once. The upload demo "
        "then used all photos for its final fit."
    )
    st.warning(
        f"The corners alone scored {scores['corners']['balanced_accuracy']:.2%} "
        "balanced accuracy. Collection conditions may reveal the label. "
        "These results apply only to this dataset."
    )
    st.caption(
        "Balanced accuracy gives the two classes equal weight. The last column "
        "also gives every leaf within its class the same weight."
    )
    rows = []
    for mode, name in [
        ("mean", "Average colour"),
        ("corners", "Corners only"),
        (report["demo"], "Full colour and texture"),
    ]:
        result = scores[mode]
        rows.append(
            {
                "Input": name,
                "Accuracy": f"{result['accuracy']:.2%}",
                "Balanced accuracy": f"{result['balanced_accuracy']:.2%}",
                "By leaf": f"{result['leaf_balanced_accuracy']:.2%}",
            }
        )
    st.table(pd.DataFrame(rows))
    st.subheader("Full model mistakes")
    labels = [_LABELS[key] for key in report["classes"]]
    st.table(
        pd.DataFrame(
            demo["confusion"],
            index=[f"Actual {v.lower()}" for v in labels],
            columns=[f"Predicted {v.lower()}" for v in labels],
        )
    )
    with st.expander("Results by round"):
        st.table(pd.DataFrame(demo["folds"], index=range(1, len(demo["folds"]) + 1)))
        st.write(
            f"Mean balanced accuracy across rounds was "
            f"{demo['mean_fold_balanced_accuracy']:.2%}."
        )
    with st.expander("What changed after JPEG compression?"):
        jpeg = demo["jpeg"]
        flips = sum(sum(values.values()) for values in jpeg["flips"].values())
        st.write(
            f"Pixels changed in {jpeg['images_changed']:,} photos. "
            f"{flips} predictions changed after recompressing each photo at "
            f"quality 75 with 4:2:0 subsampling. Balanced accuracy was "
            f"{jpeg['balanced_accuracy']:.2%}. This checks one setting only."
        )
