"""Brain CT stroke classification: bleeding / ischemia / normal (Keras CNN)."""

from functools import lru_cache

import numpy as np
import pandas as pd
import streamlit as st

from neurofusion import kaggle_models
from neurofusion.assistant_widget import remember
from neurofusion.paths import MODELS_DIR, NOTEBOOKS_DIR
from neurofusion.results import Prediction
from neurofusion.subsystems.base import SubsystemInfo
from neurofusion.ui import probability_chart, research_warning

KERNEL = "kothman72yahoocom/othman-72-brainct-strokeclassification"
MODEL_DIR = MODELS_DIR / "stroke_ct"
MODEL_FILE = "brain_stroke_cnn.keras"
MODEL_PATH = MODEL_DIR / MODEL_FILE

IMG_SIZE = 128
CLASSES = ["Bleeding", "Ischemia", "Normal"]
DESCRIPTIONS = {
    "Bleeding": "Signs consistent with a hemorrhagic stroke (bleeding in the brain).",
    "Ischemia": "Signs consistent with an ischemic stroke (blocked blood flow).",
    "Normal": "No stroke pattern detected.",
}
ICONS = {
    "Bleeding": ":material/emergency:",
    "Ischemia": ":material/warning:",
    "Normal": ":material/check_circle:",
}
BADGE_COLORS = {"Bleeding": "red", "Ischemia": "orange", "Normal": "green"}

INFO = SubsystemInfo(
    key="stroke_ct",
    title="Brain CT Stroke Classifier",
    disease="Stroke (hemorrhagic / ischemic)",
    modality="Brain CT slice (128x128 grayscale)",
    family="Deep learning",
    model="Convolutional neural network (Keras 3, TensorFlow backend)",
    inputs="One axial brain CT slice (PNG / JPG / BMP / TIFF)",
    classes=tuple(CLASSES),
    icon=":material/radiology:",
    url_path="stroke-ct",
    model_files=(MODEL_PATH,),
    notebook=NOTEBOOKS_DIR / "stroke_ct" / "othman-72-brainct-strokeclassification.ipynb",
    source=f"Kaggle notebook {KERNEL}",
    page_title="Brain CT stroke classifier",
    kind="ct",
    summary="Separates bleeding, ischemic stroke and normal brain CT slices.",
)


def download_model(force: bool = False):
    """Fetch the trained model from the notebook's Kaggle output and return its path."""
    if force and MODEL_PATH.exists():
        MODEL_PATH.unlink()
    return kaggle_models.download_kernel_file(KERNEL, MODEL_FILE, MODEL_DIR)


@lru_cache(maxsize=1)
def load_model():
    # Imported here so the page renders before TensorFlow loads.
    from tensorflow.keras.models import load_model as keras_load_model

    return keras_load_model(MODEL_PATH, compile=False)


def preprocess(file_bytes: bytes) -> np.ndarray | None:
    """Same preprocessing as the training notebook: grayscale, 128x128, scaled to 0-1."""
    import cv2

    image = cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        return None
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    return image.astype("float32")[..., np.newaxis] / 255.0


def predict(file_bytes: bytes) -> Prediction:
    image = preprocess(file_bytes)
    if image is None:
        raise ValueError("This file could not be read as an image.")
    probs = load_model().predict(image[np.newaxis], verbose=0)[0]
    best = int(np.argmax(probs))
    return Prediction(
        module=INFO.key,
        title=INFO.title,
        label=CLASSES[best],
        score=float(probs[best]),
        score_name="Confidence",
        probabilities={c: float(p) for c, p in zip(CLASSES, probs)},
        flagged=CLASSES[best] != "Normal",
        details={"description": DESCRIPTIONS[CLASSES[best]]},
    )


def render_result(prediction: Prediction, image: np.ndarray | None = None) -> None:
    label = prediction.label
    pred_col, conf_col = st.columns(2)
    pred_col.metric("Prediction", label, border=True)
    conf_col.metric("Confidence", f"{prediction.score * 100:.1f}%", border=True)
    if label == "Normal":
        st.success(DESCRIPTIONS[label], icon=ICONS[label])
    else:
        st.error(DESCRIPTIONS[label], icon=ICONS[label])

    st.markdown("**Class probabilities**")
    probability_chart(
        pd.Series(prediction.probabilities),
        f"Class probabilities; the model favors {label}",
        percent=True,
        height=220,
    )
    if image is not None:
        with st.expander("Model input (after preprocessing)"):
            st.image(
                image.squeeze(),
                clamp=True,
                width=256,
                caption=f"{IMG_SIZE}x{IMG_SIZE} grayscale, scaled to 0-1",
                alt="Preprocessed grayscale CT slice fed to the model",
            )


def render_sidebar_info() -> None:
    with st.sidebar:
        st.header("About the CT model")
        st.write(
            "A convolutional neural network trained on the Brain Stroke CT dataset "
            "to separate three classes."
        )
        for name in CLASSES:
            st.badge(name, icon=ICONS[name], color=BADGE_COLORS[name])
            st.caption(DESCRIPTIONS[name])
        st.divider()
        st.caption(f"Input: {IMG_SIZE}x{IMG_SIZE} grayscale CT slice")
        st.caption("Validation accuracy: 86.6% (1,775 images)")
        st.caption(f"Model source: Kaggle notebook `{KERNEL}`")


def _ensure_model() -> bool:
    """Make sure the model file exists, offering a Kaggle download when it does not."""
    import os

    if not MODEL_PATH.exists():
        kaggle_models.configure_credentials()
    if not MODEL_PATH.exists() and os.getenv("KAGGLE_API_TOKEN"):
        # Deployed apps (e.g. Streamlit Cloud) have no local model, so fetch it once.
        try:
            with st.spinner("Downloading the model from Kaggle..."):
                download_model()
        except Exception as exc:
            st.error(str(exc), title="Automatic model download failed")

    if MODEL_PATH.exists():
        return True
    st.error(
        f"The trained model `{MODEL_FILE}` is not available locally yet.",
        icon=":material/error:",
    )
    st.write(
        "Add your Kaggle API token to the `.env` file as `KAGGLE_API_TOKEN=...`, "
        "then download the model from the notebook output."
    )
    if st.button("Download model from Kaggle", icon=":material/download:", type="primary"):
        try:
            with st.spinner("Downloading from Kaggle..."):
                download_model()
            st.rerun()
        except Exception as exc:
            st.error(str(exc), title="Download failed")
    return False


def render() -> None:
    render_sidebar_info()
    st.title(INFO.page_title, anchor=False)
    st.caption("Upload a brain CT slice to classify it as bleeding, ischemia, or normal.")
    research_warning(
        "This is a research demo, not a medical device. "
        "Do not use it for diagnosis or treatment decisions."
    )
    if not _ensure_model():
        return

    upload_col, result_col = st.columns(2, gap="large")
    with upload_col:
        with st.container(border=True):
            st.subheader("1. Upload a CT image", anchor=False)
            uploaded = st.file_uploader(
                "Brain CT image",
                type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
                help="Axial brain CT slice in PNG, JPG, BMP, or TIFF format.",
                key="ct_upload",
            )
            if uploaded is not None:
                st.image(
                    uploaded,
                    caption=uploaded.name,
                    alt="Uploaded brain CT slice to classify",
                    width="stretch",
                )

    with result_col:
        with st.container(border=True):
            st.subheader("2. Result", anchor=False)
            if uploaded is None:
                st.info("Upload an image to see the prediction.", icon=":material/upload:")
            else:
                data = uploaded.getvalue()
                image = preprocess(data)
                if image is None:
                    st.error("This file could not be read as an image.", icon=":material/error:")
                else:
                    with st.spinner("Loading model..."):
                        prediction = predict(data)
                    remember(prediction)
                    render_result(prediction, image)
