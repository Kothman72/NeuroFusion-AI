"""Alzheimer's disease staging from brain MRI (Keras CNN, 4 dementia classes)."""

import json
from functools import lru_cache
from io import BytesIO

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from neurofusion import kaggle_models
from neurofusion.assistant_widget import remember
from neurofusion.paths import MODELS_DIR, NOTEBOOKS_DIR
from neurofusion.results import Prediction
from neurofusion.subsystems.base import SubsystemInfo

KERNEL_SLUG = "kothman72yahoocom/khaledmri-alzheimerclassification"
MODEL_DIR = MODELS_DIR / "alzheimer"
MODEL_FILENAME = "best_model.keras"
MODEL_PATH = MODEL_DIR / MODEL_FILENAME
TRAINING_LOG = MODEL_DIR / "training_log.csv"

# Same order as sorted(class_labels) in the notebook
CLASS_NAMES = ["MildDemented", "ModerateDemented", "NonDemented", "VeryMildDemented"]
IMG_SIZE = (128, 128)
NO_DISEASE_CLASS = "NonDemented"

INFO = SubsystemInfo(
    key="alzheimer",
    title="Alzheimer's MRI Classifier",
    disease="Alzheimer's disease / dementia",
    modality="Brain MRI (128x128 RGB)",
    family="Deep learning",
    model="Convolutional neural network (Keras 3, TensorFlow backend)",
    inputs="One brain MRI slice (JPG / PNG)",
    classes=tuple(CLASS_NAMES),
    icon=":material/memory:",
    url_path="alzheimer",
    model_files=(MODEL_PATH,),
    notebook=NOTEBOOKS_DIR / "alzheimer" / "khaledmri-alzheimerclassification.ipynb",
    source=f"Kaggle notebook {KERNEL_SLUG}",
    page_title="Alzheimer's MRI Classification System",
    kind="mri",
    summary="Stages dementia from a brain MRI slice and reports confidence and uncertainty.",
)

CLASS_DESCRIPTIONS = {
    "MildDemented": "Mild cognitive decline with noticeable memory loss and difficulty with complex tasks.",
    "ModerateDemented": "Moderate cognitive decline with increased confusion and behavioral changes.",
    "NonDemented": "No significant dementia indicators. Brain MRI appears normal.",
    "VeryMildDemented": "Very mild cognitive decline, often difficult to detect without clinical assessment.",
}

_CSS = """
<style>
    .prediction-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white; padding: 2rem; border-radius: 10px; text-align: center;
        margin: 1rem 0; box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
    }
    .prediction-card-high { background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%); }
    .prediction-card-medium { background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); }
    .prediction-card-low { background: linear-gradient(135deg, #fa709a 0%, #fee140 100%); }
    .metric-box {
        background-color: #f0f2f6; padding: 1.5rem; border-radius: 8px; margin: 1rem 0;
        border-left: 4px solid #0066cc; color: #262730;
    }
    .info-box {
        background-color: #e3f2fd; border-left: 4px solid #2196F3; padding: 1rem;
        border-radius: 5px; margin: 1rem 0; color: #262730;
    }
    .warning-box {
        background-color: #fff3e0; border-left: 4px solid #ff9800; padding: 1rem;
        border-radius: 5px; margin: 1rem 0; color: #262730;
    }
    .disclaimer {
        font-size: 0.85rem; color: #666; font-style: italic; padding: 1rem;
        border-top: 1px solid #ddd; margin-top: 2rem;
    }
</style>
"""


def inject_css() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def get_model_path():
    """Return the local model path, downloading it from the Kaggle notebook output on first use."""
    return kaggle_models.download_kernel_file(KERNEL_SLUG, MODEL_FILENAME, MODEL_DIR)


@lru_cache(maxsize=1)
def load_model():
    import tensorflow as tf  # noqa: F401  (Keras 3 runs on the TensorFlow backend)
    from keras.models import load_model as keras_load_model

    return keras_load_model(get_model_path(), compile=False)


def preprocess(image: Image.Image) -> np.ndarray:
    image = image.convert("RGB").resize(IMG_SIZE)
    return np.asarray(image, dtype=np.float32)[np.newaxis] / 255.0


def get_severity_label(confidence: float):
    """Return the display label and bucket for a confidence value."""
    if confidence >= 0.85:
        return "🔴 High Confidence", "High"
    if confidence >= 0.70:
        return "🟡 Moderate Confidence", "Medium"
    return "🟢 Low Confidence", "Low"


def get_class_description(class_name: str) -> str:
    return CLASS_DESCRIPTIONS.get(class_name, "Unknown classification")


def predict(image_bytes: bytes) -> Prediction:
    image = Image.open(BytesIO(image_bytes))
    probabilities = load_model().predict(preprocess(image), verbose=0)[0]
    best = int(np.argmax(probabilities))
    ordered = np.sort(probabilities)
    entropy = float(-np.sum(probabilities * np.log(probabilities + 1e-10)))
    runner_up = int(np.argsort(probabilities)[-2])
    return Prediction(
        module=INFO.key,
        title=INFO.title,
        label=CLASS_NAMES[best],
        score=float(probabilities[best]),
        score_name="Confidence",
        probabilities={n: float(p) for n, p in zip(CLASS_NAMES, probabilities)},
        flagged=CLASS_NAMES[best] != NO_DISEASE_CLASS,
        details={
            "runner_up": CLASS_NAMES[runner_up],
            "runner_up_probability": float(probabilities[runner_up]),
            "confidence_gap": float(ordered[-1] - ordered[-2]),
            "entropy": entropy,
        },
    )


def render_card(prediction: Prediction) -> None:
    best_class, best_confidence = prediction.label, prediction.score
    severity_label, severity_type = get_severity_label(best_confidence)
    card_class = f"prediction-card prediction-card-{severity_type.lower()}"
    st.markdown(
        f"""
        <div class="{card_class}">
            <h2 style="margin: 0; font-size: 2rem; color: white;">{best_class}</h2>
            <p style="margin: 0.5rem 0 0 0; font-size: 1.3rem;">{best_confidence:.1%} Confidence</p>
            <p style="margin: 0.5rem 0 0 0; font-size: 0.9rem;">{severity_label}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="metric-box">
            <strong>📋 Classification Details:</strong><br>
            {get_class_description(best_class)}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_details(prediction: Prediction, filename: str, show_export: bool = True) -> None:
    probabilities = list(prediction.probabilities.values())
    best_class, best_confidence = prediction.label, prediction.score

    st.subheader("Probability Breakdown")
    left, right = st.columns([2, 1])
    with left:
        st.bar_chart(pd.DataFrame({"Probability": probabilities}, index=CLASS_NAMES))
    with right:
        st.markdown("**Score Summary:**")
        for name, prob in zip(CLASS_NAMES, probabilities):
            bar = "█" * int(prob * 20) + "░" * (20 - int(prob * 20))
            st.text(f"{name}\n{bar} {prob:.1%}\n")

    st.subheader("Analysis Metrics")
    details = prediction.details
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Top Prediction", best_class, f"{best_confidence:.1%}")
    c2.metric("Runner-up", details["runner_up"], f"{details['runner_up_probability']:.1%}")
    c3.metric(
        "Confidence Gap",
        f"{details['confidence_gap']:.1%}",
        "High" if details["confidence_gap"] > 0.2 else "Low",
    )
    c4.metric(
        "Model Uncertainty",
        f"{details['entropy']:.2f}",
        "Low" if details["entropy"] < 1.0 else "High",
    )

    if show_export:
        st.subheader("Export Results")
        stem = filename.rsplit(".", 1)[0]
        report = (
            "Prediction Analysis Report\n"
            f"MRI Filename: {filename}\n"
            "========================================\n\n"
            "PRIMARY PREDICTION:\n"
            f"Class: {best_class}\nConfidence: {best_confidence:.1%}\n\n"
            "ALL CLASS PROBABILITIES:\n"
            + "\n".join(f"{n}: {p:.2%}" for n, p in zip(CLASS_NAMES, probabilities))
            + "\n\nMODEL METRICS:\n"
            f"Confidence Gap: {details['confidence_gap']:.2%}\n"
            f"Entropy: {details['entropy']:.2f}\n"
            "========================================\n"
        )
        payload = {
            "filename": filename,
            "prediction": best_class,
            "confidence": best_confidence,
            "probabilities": prediction.probabilities,
            "metrics": {
                "confidence_gap": details["confidence_gap"],
                "entropy": details["entropy"],
            },
        }
        col1, col2 = st.columns(2)
        col1.download_button(
            "📥 Download Report (TXT)",
            report,
            file_name=f"mri_analysis_{stem}.txt",
            mime="text/plain",
            key="alz_txt",
        )
        col2.download_button(
            "📥 Download Report (JSON)",
            json.dumps(payload, indent=2),
            file_name=f"mri_analysis_{stem}.json",
            mime="application/json",
            key="alz_json",
        )

    st.markdown(
        """
        <div class="disclaimer">
        ⚠️ <strong>Medical Disclaimer:</strong> This AI model is a research tool for educational
        purposes only. It is NOT intended for clinical diagnosis or treatment decisions. All results
        should be reviewed and validated by qualified medical professionals. The accuracy of
        predictions depends on image quality and may not be 100% reliable.
        </div>
        """,
        unsafe_allow_html=True,
    )


def render() -> None:
    inject_css()
    st.title(f"🧠 {INFO.page_title}")

    col1, col2 = st.columns([2, 1])
    with col1:
        st.markdown(
            """
            **Advanced Brain MRI Analysis using Deep Learning**

            This AI-powered system analyzes brain MRI scans to identify dementia indicators.
            Upload an MRI image to get an instant prediction and confidence score.
            """
        )
    with col2:
        st.info("📊 **Model Info**\n- Architecture: CNN\n- Input: 128×128 RGB\n- Classes: 4")

    st.header("Upload MRI Image")
    uploaded = st.file_uploader(
        "Select an MRI image (JPG, PNG)", type=["jpg", "jpeg", "png"], key="alz_upload"
    )
    if uploaded is None:
        st.markdown(
            """
            <div class="info-box">
            <strong>📌 How to use:</strong>
            <ol>
                <li>Upload a brain MRI scan image (JPEG or PNG format)</li>
                <li>The model will analyze the image in real-time</li>
                <li>View the prediction and confidence score</li>
                <li>See detailed classification breakdown</li>
            </ol>
            </div>
            <div class="warning-box">
            <strong>⚠️ Important Disclaimer:</strong><br>
            This tool is for educational and research purposes only.
            It should NOT be used for medical diagnosis without professional review.
            Always consult qualified healthcare professionals.
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    image_bytes = uploaded.getvalue()
    left, right = st.columns(2)
    with left:
        st.subheader("Uploaded MRI Image")
        st.image(Image.open(BytesIO(image_bytes)), width="stretch", caption=uploaded.name)
    with right:
        st.subheader("Analysis Results")
        try:
            with st.spinner("⏳ Loading model (first run downloads it from Kaggle)..."):
                prediction = predict(image_bytes)
        except Exception as exc:
            st.error(f"❌ Could not analyze the image: {exc}")
            st.info(
                "Make sure the model file exists in `models/alzheimer` or that your "
                "Kaggle credentials are configured."
            )
            return
        remember(prediction)
        render_card(prediction)
    render_details(prediction, uploaded.name)
