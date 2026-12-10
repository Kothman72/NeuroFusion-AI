"""Epilepsy type classification from tabular clinical features (scikit-learn pipeline)."""

import json
from functools import lru_cache

import joblib
import pandas as pd
import streamlit as st

from neurofusion.assistant_widget import remember
from neurofusion.paths import MODELS_DIR, NOTEBOOKS_DIR
from neurofusion.results import Prediction
from neurofusion.subsystems.base import SubsystemInfo
from neurofusion.ui import probability_chart, research_warning

MODEL_DIR = MODELS_DIR / "epilepsy"
PIPELINE_PATH = MODEL_DIR / "epilepsy_pipeline.joblib"
METADATA_PATH = MODEL_DIR / "metadata.json"

# Widget bounds and defaults for numeric inputs: (min, max, default, step)
NUMERIC_INPUTS = {
    "Age": (1, 90, 40, 1),
    "Weight": (10.0, 200.0, 65.0, 0.1),
    "Height": (100.0, 220.0, 165.0, 0.1),
    "Seizure Frequency": (0, 50, 2, 1),
    "Seizure Duration": (0, 600, 60, 1),
}
PATIENT_FIELDS = ["Age", "Gender", "Weight", "Height"]
SEIZURE_FIELDS = [
    "Seizure Frequency",
    "Seizure Duration",
    "Seizure Onset Type",
    "Aura Before Seizure",
    "Loss of Consciousness",
    "Muscle Stiffness",
    "Jerky Movements",
    "Blank Stare Episodes",
    "Eye Rolling",
    "Postictal Confusion",
]
NO_DISEASE_CLASS = "No_Epilepsy"
LOW_PRECISION_CLASS = "Unknown Epilepsy"

INFO = SubsystemInfo(
    key="epilepsy",
    title="Epilepsy Type Classifier",
    disease="Epilepsy",
    modality="Clinical / seizure features (tabular, 33 variables)",
    family="Machine learning",
    model="Scikit-learn pipeline: imputation + one-hot encoding + HistGradientBoosting",
    inputs="Patient profile, seizure characteristics, triggers, history and imaging findings",
    classes=(
        "Focal Epilepsy",
        "Generalized Epilepsy",
        "No_Epilepsy",
        "Structural Epilepsy",
        "Unknown Epilepsy",
    ),
    icon=":material/electric_bolt:",
    url_path="epilepsy",
    model_files=(PIPELINE_PATH, METADATA_PATH),
    notebook=NOTEBOOKS_DIR / "epilepsy" / "khaled72-ml-epilepsy-classification.ipynb",
    source="Kaggle: rahulkumarcodefiles/epilepsy-dataset (CC0)",
    page_title="Epilepsy type classifier",
    kind="clinical",
    summary="Predicts the epilepsy type from seizure characteristics, triggers and medical history.",
)


@lru_cache(maxsize=1)
def load_model():
    pipeline = joblib.load(PIPELINE_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    feature_names = [feature["name"] for feature in metadata["features"]]
    if list(pipeline.feature_names_in_) != feature_names:
        raise ValueError("The saved model and its metadata describe different features.")
    return pipeline, metadata


def categorical_options(pipeline):
    """Read the allowed values of each categorical feature from the fitted encoder."""
    transformer = pipeline.named_steps["preprocess"]
    columns = transformer.transformers_[1][2]
    encoder = transformer.named_transformers_["categorical"].named_steps["onehot"]
    return {column: list(values) for column, values in zip(columns, encoder.categories_)}


def default_values() -> dict:
    """A valid example patient built from the widget defaults (used for health checks)."""
    pipeline, metadata = load_model()
    options = categorical_options(pipeline)
    values = {}
    for feature in metadata["features"]:
        name = feature["name"]
        values[name] = NUMERIC_INPUTS[name][2] if name in NUMERIC_INPUTS else options[name][0]
    return values


def predict(values: dict) -> Prediction:
    pipeline, metadata = load_model()
    feature_names = [feature["name"] for feature in metadata["features"]]
    row = pd.DataFrame({name: [values[name]] for name in feature_names})
    probabilities = pd.Series(pipeline.predict_proba(row)[0], index=pipeline.classes_)
    label = str(probabilities.idxmax())
    return Prediction(
        module=INFO.key,
        title=INFO.title,
        label=label,
        score=float(probabilities[label]),
        score_name="Model confidence",
        probabilities={str(k): float(v) for k, v in probabilities.items()},
        flagged=label != NO_DISEASE_CLASS,
        details={"low_precision_class": label == LOW_PRECISION_CLASS},
    )


def _feature_input(name, options, prefix):
    key = f"{prefix}feature_{name}"
    if name in NUMERIC_INPUTS:
        low, high, default, step = NUMERIC_INPUTS[name]
        return st.number_input(
            name, min_value=low, max_value=high, value=default, step=step, key=key
        )
    values = options[name]
    if len(values) <= 3:
        return st.segmented_control(name, values, default=values[0], required=True, key=key)
    return st.selectbox(name, values, key=key)


def _render_fields(names, options, prefix, columns=2):
    values = {}
    grid = st.columns(columns)
    for index, name in enumerate(names):
        with grid[index % columns]:
            values[name] = _feature_input(name, options, prefix)
    return values


def render_inputs(prefix: str = "epi_") -> dict:
    """Draw every input widget and return the entered values (no form, no submit button)."""
    pipeline, metadata = load_model()
    feature_names = [feature["name"] for feature in metadata["features"]]
    options = categorical_options(pipeline)
    history_fields = [n for n in feature_names if n not in PATIENT_FIELDS + SEIZURE_FIELDS]
    with st.container(border=True):
        st.subheader("Patient")
        values = _render_fields(PATIENT_FIELDS, options, prefix)
    with st.container(border=True):
        st.subheader("Seizure characteristics")
        values |= _render_fields(SEIZURE_FIELDS, options, prefix)
    with st.container(border=True):
        st.subheader("Triggers, history and medical findings")
        values |= _render_fields(history_fields, options, prefix, columns=3)
    return values


def render_result(prediction: Prediction) -> None:
    probabilities = pd.Series(prediction.probabilities)
    st.subheader("Result")
    with st.container(border=True, horizontal=True):
        st.metric("Predicted class", prediction.label, border=False)
        st.metric("Model confidence", f"{prediction.score:.0%}", border=False)
    if prediction.label == LOW_PRECISION_CLASS:
        st.info(
            "This class had the lowest precision (about 45%) in the exploratory "
            "evaluation, so treat this prediction with extra caution.",
            icon=":material/info:",
        )
    probability_chart(
        probabilities,
        f"Predicted class probabilities, highest for {prediction.label} at {prediction.score:.0%}",
    )
    st.caption(
        "Probabilities are model scores, not calibrated clinical risk. Inputs far "
        "outside the training data (ages 1-80, height 123-205 cm, weight up to "
        "about 125 kg) are unreliable."
    )


def render_model_card() -> None:
    _, metadata = load_model()
    report = metadata["holdout_classification_report"]
    with st.expander("About the model"):
        st.write(
            f"{metadata['selected_parameters']['classifier']} trained on "
            f"{metadata['train_rows']:,} rows; exploratory holdout of {metadata['holdout_rows']:,} "
            f"rows: accuracy **{report['accuracy']:.3f}**, macro F1 "
            f"**{report['macro avg']['f1-score']:.3f}** (cross-validated macro F1 "
            f"{metadata['cv_macro_f1']:.3f}). {metadata['holdout_note']}."
        )
        table = pd.DataFrame(
            {k: v for k, v in report.items() if k in metadata["classes"]}
        ).T[["precision", "recall", "f1-score", "support"]]
        st.dataframe(table.round(3), alt="Per-class holdout precision, recall, F1 and support")


def render() -> None:
    st.title(INFO.page_title, icon=":material/electric_bolt:")
    research_warning(
        "Research demonstration only. This model is not clinically validated and must "
        "not be used for diagnosis or treatment."
    )
    try:
        load_model()
    except FileNotFoundError:
        st.error(
            "The saved pipeline was not found in the `models/epilepsy` folder. "
            "Run the notebook to train and save it first."
        )
        return
    except ValueError as exc:
        st.error(str(exc))
        return

    with st.form("epilepsy_patient_form"):
        values = render_inputs()
        submitted = st.form_submit_button("Predict", type="primary", icon=":material/psychology:")
    if submitted:
        prediction = predict(values)
        remember(prediction)
        render_result(prediction)
    render_model_card()
