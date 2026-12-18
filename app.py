from pathlib import Path
import json
import numpy as np
import pandas as pd
import streamlit as st
from tensorflow import keras

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Wheat Seed Classifier", layout="centered")

@st.cache_resource
def load_artifacts():
    metadata = json.loads((ROOT / "artifacts" / "preprocessing.json").read_text(encoding="utf-8"))
    model = keras.models.load_model(ROOT / "artifacts" / "wheat_model.keras", compile=False)
    return model, metadata

model, metadata = load_artifacts()
st.title("Wheat Seed Classifier")
st.write("Predict the wheat variety using seven geometric kernel measurements.")
st.caption("Educational model trained on the UCI Seeds dataset. Predictions are not a laboratory identification.")

labels = ["Area", "Perimeter", "Compactness", "Kernel length", "Kernel width",
          "Asymmetry coefficient", "Groove length"]
with st.form("measurements"):
    values = []
    for label, default in zip(labels, metadata["example"]):
        values.append(st.number_input(label, min_value=0.0, value=float(default), format="%.4f"))
    submitted = st.form_submit_button("Predict variety")

if submitted:
    x = np.asarray(values, dtype=np.float64)
    if not np.isfinite(x).all():
        st.error("Enter finite numerical measurements.")
    else:
        if ((x < np.asarray(metadata["training_min"])) |
            (x > np.asarray(metadata["training_max"]))).any():
            st.warning("One or more values are outside the training range. The prediction may be unreliable.")
        scaled = ((x - np.asarray(metadata["mean"])) / np.asarray(metadata["scale"])).astype(np.float32)
        probs = model.predict(scaled.reshape(1, -1), verbose=0)[0]
        index = int(np.argmax(probs))
        st.success(f"Predicted variety: {metadata['classes'][index]}")
        st.metric("Model probability (not calibrated)", f"{probs[index]:.1%}")
        st.bar_chart(pd.DataFrame({"Variety": metadata["classes"], "Probability": probs}).set_index("Variety"))

with st.expander("Model evaluation"):
    st.write("Selected architecture:", metadata["selected_model"])
    st.write(f"Held-out test accuracy: {metadata['test_accuracy']:.1%} on {metadata['test_sample_count']} samples.")
    st.image(str(ROOT / "artifacts" / "confusion_matrix.png"), caption="Held-out test confusion matrix")
