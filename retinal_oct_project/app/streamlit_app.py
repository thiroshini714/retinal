"""Streamlit interface: upload a retinal OCT image and view the trained model's prediction.

Run:  streamlit run app/streamlit_app.py
The model folder (best_model.pt + model_card.json) defaults to ./models; override with
RETINA_OCT_MODEL_DIR. Every prediction comes from the exported trained model.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from retina_oct.explainability.gradcam import overlay  # noqa: E402
from retina_oct.inference.predictor import InvalidImageError, Predictor, validate_upload  # noqa: E402

MODEL_DIR = Path(os.environ.get("RETINA_OCT_MODEL_DIR", ROOT / "models"))

CLASS_INFO = {
    "CNV": "Choroidal neovascularisation: abnormal new blood vessels growing from the choroid beneath the "
           "retina, typically associated with neovascular (wet) age-related macular degeneration.",
    "DME": "Diabetic macular edema: fluid accumulation and thickening in the macula caused by leaking retinal "
           "vessels in diabetic retinopathy.",
    "DRUSEN": "Drusen: yellowish extracellular deposits between the retinal pigment epithelium and Bruch's "
              "membrane, a characteristic finding in early age-related macular degeneration.",
    "NORMAL": "No abnormality of the four modelled categories detected: the retinal layers appear normal to the model.",
}

DISCLAIMER = ("**Educational prototype - not a clinical diagnostic tool.** Predictions come from a deep learning "
              "model trained on the public OCT2017 dataset and can be wrong. They must not be used for diagnosis "
              "or treatment decisions. Consult a qualified ophthalmologist.")

st.set_page_config(page_title="Retinal OCT Classifier", page_icon="👁️", layout="wide")


@st.cache_resource(show_spinner="Loading trained model...")
def load_predictor(model_dir: str) -> Predictor:
    return Predictor(model_dir)


def main() -> None:
    st.title("Retinal Disease Detection from OCT Images")
    st.warning(DISCLAIMER)

    try:
        predictor = load_predictor(str(MODEL_DIR))
    except FileNotFoundError as exc:
        st.error(f"No trained model found. {exc}")
        st.stop()
    except Exception as exc:  # corrupted or incompatible checkpoint
        st.error(f"The model could not be loaded: {type(exc).__name__}: {exc}")
        st.stop()

    card = predictor.card
    with st.sidebar:
        st.header("Model")
        st.write(f"**Experiment:** `{card['experiment']}`")
        st.write(f"**Architecture:** {card['params']['model']} ({card['params'].get('mode', 'trained from scratch')})")
        st.write(f"**Input:** {card['preprocessing']['image_size']}x{card['preprocessing']['image_size']} grayscale")
        st.write(f"**Selected by:** validation macro-F1 = {card['selection']['val_macro_f1']:.4f}")
        if card.get("test_metrics"):
            tm = card["test_metrics"]
            st.write(f"**Official test set:** accuracy {tm['accuracy']:.4f}, macro-F1 {tm['macro_f1']:.4f}")
        st.write(f"**Device:** {predictor.device}")
        show_cam = st.checkbox("Show Grad-CAM explanation", value=True)

    uploaded = st.file_uploader("Upload a retinal OCT B-scan", type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"])
    if uploaded is None:
        st.info("Upload a JPEG/PNG/BMP/TIFF OCT image to get a prediction.")
        return

    try:
        validated = validate_upload(uploaded.getvalue(), uploaded.name)
    except InvalidImageError as exc:
        st.error(str(exc))
        return
    for warning in validated.warnings:
        st.warning(warning)

    col_img, col_res = st.columns([1, 1])
    with col_img:
        st.subheader("Uploaded image")
        st.image(validated.image, caption=f"{uploaded.name} - {validated.image.width}x{validated.image.height}",
                 use_container_width=True)

    try:
        result = predictor.predict(validated.image)
    except Exception as exc:
        st.error(f"Prediction failed: {type(exc).__name__}: {exc}")
        return

    with col_res:
        st.subheader("Prediction")
        st.metric("Predicted category", result["label"], f"confidence {result['confidence']:.1%}")
        st.write(CLASS_INFO[result["label"]])
        st.write("**Probability for each category**")
        for name, p in sorted(result["probabilities"].items(), key=lambda kv: -kv[1]):
            st.progress(float(p), text=f"{name}: {p:.2%}")
        if result["confidence"] < 0.6:
            st.info("Low confidence: the model is uncertain between categories for this image.")

    if show_cam:
        st.subheader("Grad-CAM: regions that most influenced the prediction")
        try:
            gray, heat = predictor.gradcam(validated.image)
            c1, c2 = st.columns(2)
            c1.image(gray, caption="Model input (resized grayscale)", clamp=True, use_container_width=True)
            c2.image(overlay(gray, heat), caption=f"Grad-CAM for '{result['label']}'", clamp=True,
                     use_container_width=True)
            st.caption("Warm colours mark areas with the strongest influence on the predicted class. Highlighted "
                       "regions show what the model used, not a verified lesion location.")
        except Exception as exc:
            st.error(f"Grad-CAM could not be computed: {type(exc).__name__}: {exc}")


if __name__ == "__main__":
    main()
