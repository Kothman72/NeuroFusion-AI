"""Brain tumor classification from MRI (Keras CNN, 30 classes = 10 tumor types x 3 MRI sequences)."""

import logging
from functools import lru_cache
from io import BytesIO

import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

from neurofusion import kaggle_models
from neurofusion.assistant_widget import remember
from neurofusion.paths import MODELS_DIR, NOTEBOOKS_DIR
from neurofusion.results import Prediction
from neurofusion.subsystems.base import SubsystemInfo
from neurofusion.ui import research_warning

KERNEL_SLUG = "kothman72yahoocom/khaled-braintumor-mri-classification"
MODEL_DIR = MODELS_DIR / "brain_tumor"
MODEL_FILENAME = "best_brain_tumor_model.keras"
MODEL_PATH = MODEL_DIR / MODEL_FILENAME
INPUT_SIZE = (224, 224)

# This order is the LabelEncoder mapping printed by the training notebook.
CLASS_NAMES = tuple(
    f"{tumor} {sequence}"
    for tumor in (
        "Astrocytoma",
        "Ependymoma",
        "Glioma",
        "Hemangiopericytoma",
        "Meningioma",
        "Neurocytoma",
        "Normal",
        "Oligodendroglioma",
        "Other",
        "Schwannoma",
    )
    for sequence in ("T1", "T1C+", "T2")
)

INFO = SubsystemInfo(
    key="brain_tumor",
    title="Brain Tumor MRI Classifier",
    disease="Brain tumors",
    modality="Brain MRI (224x224 RGB; T1, T1C+, T2 sequences)",
    family="Deep learning",
    model="Convolutional neural network (Keras 3, TensorFlow backend)",
    inputs="One brain MRI image (JPG / PNG / BMP)",
    classes=CLASS_NAMES,
    icon=":material/biotech:",
    url_path="brain-tumor",
    model_files=(MODEL_PATH,),
    notebook=NOTEBOOKS_DIR / "brain_tumor" / "khaled-braintumor-mri-classification.ipynb",
    source=f"Kaggle notebook {KERNEL_SLUG}",
    page_title="Brain MRI classifier",
    kind="mri",
    summary="Recognises 10 tumor types across T1, T1C+ and T2 MRI sequences.",
)


def get_model_path():
    """Return the local model, downloading it from the Kaggle notebook output once."""
    return kaggle_models.download_kernel_file(KERNEL_SLUG, MODEL_FILENAME, MODEL_DIR)


@lru_cache(maxsize=1)
def load_model():
    model_path = get_model_path()

    import tensorflow as tf

    model = tf.keras.models.load_model(model_path, compile=False)
    if model.input_shape[1:] != (*INPUT_SIZE, 3) or model.output_shape[-1] != len(CLASS_NAMES):
        raise ValueError("The model's input or output shape does not match the notebook.")
    return model


def ranked_scores(model, image_bytes: bytes):
    import tensorflow as tf

    image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, INPUT_SIZE) / 255.0
    scores = np.asarray(model(tf.expand_dims(image, 0), training=False))[0]
    if scores.shape != (len(CLASS_NAMES),) or not np.all(np.isfinite(scores)):
        raise ValueError("The model returned invalid prediction scores.")
    if np.any(scores < 0) or np.any(scores > 1) or not np.isclose(scores.sum(), 1, atol=1e-4):
        raise ValueError("The model returned scores that are not valid probabilities.")
    return sorted(zip(CLASS_NAMES, scores), key=lambda item: item[1], reverse=True)


def predict(image_bytes: bytes) -> Prediction:
    ranked = ranked_scores(load_model(), image_bytes)
    label, score = ranked[0]
    return Prediction(
        module=INFO.key,
        title=INFO.title,
        label=label,
        score=float(score),
        score_name="Model score",
        probabilities={name: float(value) for name, value in ranked},
        flagged=not label.startswith("Normal"),
        details={"top3": [(name, float(value)) for name, value in ranked[:3]]},
    )


def validate_image(image_bytes: bytes) -> bool:
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            if image.format not in {"JPEG", "PNG", "BMP"}:
                raise ValueError("Unsupported image format.")
            image.load()
        return True
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        return False


def render_result(prediction: Prediction) -> None:
    st.metric("Top predicted class", prediction.label, border=True)
    st.metric("Model score", f"{prediction.score:.1%}", border=True)
    st.caption("Model scores are not calibrated clinical probabilities.")
    st.markdown("**Top three model scores**")
    for name, value in prediction.details["top3"]:
        st.progress(float(value), text=f"{name} - {value:.1%}")


def render() -> None:
    st.title(INFO.page_title, icon=":material/biotech:")
    st.caption("Explore a CNN trained on 30 brain MRI image classes.")
    research_warning(
        "Research and educational use only. This model is not a medical device and "
        "must not be used for diagnosis or treatment decisions."
    )

    upload_col, result_col = st.columns(2, gap="large")
    with upload_col:
        st.subheader("1. Upload an MRI", icon=":material/upload_file:")
        st.caption(
            "Use an image similar to the notebook's dataset. Do not upload identifiable patient data."
        )
        uploaded = st.file_uploader(
            "Choose an MRI image",
            type=["jpg", "jpeg", "png", "bmp"],
            max_upload_size=20,
            key="tumor_upload",
        )
        image_bytes = None
        if uploaded is not None:
            image_bytes = uploaded.getvalue()
            if validate_image(image_bytes):
                st.image(
                    Image.open(BytesIO(image_bytes)),
                    caption="Uploaded image",
                    alt="Uploaded MRI image",
                    width="stretch",
                )
            else:
                st.error("The image could not be opened. Please upload a valid JPG, PNG, or BMP.")
                image_bytes = None
        analyze = st.button(
            "Analyze image",
            type="primary",
            icon=":material/analytics:",
            disabled=image_bytes is None,
            width="stretch",
            key="tumor_analyze",
        )

    with result_col:
        st.subheader("2. Review the result", icon=":material/insights:")
        if analyze and image_bytes is not None:
            try:
                with st.spinner("Loading the model and analyzing the image..."):
                    prediction = predict(image_bytes)
                remember(prediction)
                render_result(prediction)
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                logging.exception("Model loading or inference failed")
                st.error(f"Could not analyze the image: {exc}")
        else:
            st.info(
                "Upload an image and select **Analyze image** to see the model's top predictions."
            )
