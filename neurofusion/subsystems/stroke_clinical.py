"""Cerebral stroke risk prediction from clinical data (soft-voting ML ensemble)."""

import json
import sys
from functools import lru_cache

import joblib
import pandas as pd
import streamlit as st

from neurofusion.assistant_widget import remember
from neurofusion.paths import DATA_DIR, MODELS_DIR, NOTEBOOKS_DIR
from neurofusion.results import Prediction
from neurofusion.subsystems import stroke_features
from neurofusion.subsystems.base import SubsystemInfo
from neurofusion.ui import research_warning

# The saved pipeline pickles its feature-engineering function by the module name "stroke_features".
sys.modules.setdefault("stroke_features", stroke_features)

MODEL_DIR = MODELS_DIR / "stroke_clinical"
PIPELINE_PATH = MODEL_DIR / "stroke_pipeline.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"
DATASET_PATH = DATA_DIR / "stroke_clinical" / "stroke_data.csv"
MODES = ["Balanced", "High sensitivity"]

INFO = SubsystemInfo(
    key="stroke_clinical",
    title="Clinical Stroke Risk Predictor",
    disease="Cerebral stroke (risk)",
    modality="Clinical data (tabular, 10 variables)",
    family="Machine learning",
    model="Soft-voting ensemble: Logistic Regression (splines) + HistGradientBoosting + XGBoost",
    inputs="Demographics, hypertension, heart disease, glucose, BMI, smoking status",
    classes=("No stroke", "Stroke"),
    icon=":material/stethoscope:",
    url_path="stroke-clinical",
    model_files=(PIPELINE_PATH, METADATA_PATH),
    notebook=NOTEBOOKS_DIR
    / "stroke_clinical"
    / "khaled-clinicaldata-ml-cerebralstroke-prediction.ipynb",
    source="Kaggle: shashwatwork Cerebral Stroke Prediction - Imbalanced Dataset",
    page_title="Cerebral stroke risk prediction",
    kind="clinical",
    summary="Estimates stroke risk from routine clinical values, with a balanced or high-sensitivity mode.",
)


@lru_cache(maxsize=1)
def load_artifacts():
    pipeline = joblib.load(PIPELINE_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return pipeline, metadata


def default_patient() -> dict:
    return {
        "gender": "Female",
        "age": 60.0,
        "hypertension": 0,
        "heart_disease": 0,
        "ever_married": "Yes",
        "work_type": "Private",
        "Residence_type": "Urban",
        "avg_glucose_level": 100.0,
        "bmi": 27.0,
        "smoking_status": "never smoked",
    }


def predict(patient: dict, mode: str | None = "Balanced") -> Prediction:
    pipeline, meta = load_artifacts()
    frame = pd.DataFrame([patient])
    risk = float(pipeline.predict_proba(frame)[0, 1])
    key = "screening" if mode == "High sensitivity" else "balanced"
    threshold = meta["thresholds"][key]
    base_rate = meta["stroke_base_rate"]
    flagged = risk >= threshold
    return Prediction(
        module=INFO.key,
        title=INFO.title,
        label="Elevated stroke risk" if flagged else "Not flagged",
        score=risk,
        score_name="Estimated stroke risk",
        probabilities={"No stroke": 1.0 - risk, "Stroke": risk},
        flagged=flagged,
        details={
            "mode": mode or "Balanced",
            "threshold": float(threshold),
            "relative_to_average": risk / base_rate,
            "patient": patient,
        },
    )


def render_inputs(prefix: str = "stroke_") -> tuple[dict, str | None]:
    """Draw the input widgets and return (patient record, decision mode)."""
    _, meta = load_artifacts()
    cats = meta["categories"]
    ranges = meta["numeric_ranges"]
    smoking_options = sorted(set(cats["smoking_status"]) | {"unknown"})

    col1, col2 = st.columns(2)
    with col1:
        gender = st.selectbox("Gender", cats["gender"], key=f"{prefix}gender")
        age = st.number_input(
            "Age (years)", min_value=0.0, max_value=120.0, value=60.0, step=1.0, key=f"{prefix}age"
        )
        ever_married = st.selectbox("Ever married", cats["ever_married"], key=f"{prefix}married")
        work_type = st.selectbox("Work type", cats["work_type"], key=f"{prefix}work")
        residence = st.selectbox("Residence type", cats["Residence_type"], key=f"{prefix}resid")
    with col2:
        glucose = st.number_input(
            "Average glucose level (mg/dL)",
            min_value=ranges["avg_glucose_level"][0],
            max_value=500.0,
            value=100.0,
            key=f"{prefix}glucose",
        )
        bmi = st.number_input(
            "BMI", min_value=ranges["bmi"][0], max_value=100.0, value=27.0, step=0.1,
            key=f"{prefix}bmi",
        )
        smoking = st.selectbox("Smoking status", smoking_options, key=f"{prefix}smoking")
        hypertension = st.toggle("Hypertension", key=f"{prefix}hypertension")
        heart_disease = st.toggle("Heart disease", key=f"{prefix}heart_disease")

    mode = st.segmented_control(
        "Decision mode",
        MODES,
        default="Balanced",
        help="High sensitivity flags more patients to catch more strokes, "
        "at the cost of more false alarms.",
        key=f"{prefix}mode",
    )
    patient = {
        "gender": gender,
        "age": age,
        "hypertension": int(hypertension),
        "heart_disease": int(heart_disease),
        "ever_married": ever_married,
        "work_type": work_type,
        "Residence_type": residence,
        "avg_glucose_level": glucose,
        "bmi": bmi,
        "smoking_status": smoking,
    }
    return patient, mode


def render_result(prediction: Prediction) -> None:
    details = prediction.details
    threshold = details["threshold"]
    label = details["mode"].lower()
    st.divider()
    left, right = st.columns(2)
    left.metric("Estimated stroke risk", f"{prediction.score:.1%}")
    right.metric("Relative to the average patient", f"{details['relative_to_average']:.1f}x")
    if prediction.flagged:
        st.warning(
            f"Estimated risk is above the {label} threshold ({threshold:.1%}). "
            "A clinical follow-up is recommended.",
            title="Flagged: elevated risk",
        )
    else:
        st.success(
            f"Estimated risk is below the {label} threshold ({threshold:.1%}). "
            "Switch to high sensitivity mode for a more cautious screening.",
            title="Not flagged",
        )


def render_model_card() -> None:
    _, meta = load_artifacts()
    with st.expander("About the model"):
        test = meta["test_metrics"]
        st.write(
            f"{meta['model']}. Held-out test ROC AUC: **{test['balanced']['ROC AUC']:.2f}**, "
            f"PR AUC: **{test['balanced']['PR AUC']:.2f}** "
            f"(strokes are only {meta['stroke_base_rate']:.1%} of the training data)."
        )
        st.dataframe(
            pd.DataFrame(test).T[["Accuracy", "Precision", "Recall", "F1"]].round(3),
            alt="Test-set accuracy, precision, recall and F1 for each decision threshold",
        )
        st.caption(
            "This tool is a research prototype, not a medical device. "
            "It must not replace professional medical judgement."
        )


def render() -> None:
    st.title(INFO.page_title, icon=":material/stethoscope:")
    st.caption("Enter the patient's clinical data to estimate the stroke risk.")
    research_warning(
        "Research prototype, not a medical device. It must not replace professional "
        "medical judgement."
    )
    try:
        load_artifacts()
    except FileNotFoundError:
        st.error(
            "Model files not found in the `models/stroke_clinical/` folder. "
            "Run the notebook first to train and save the pipeline.",
            title="Model not available",
        )
        return

    with st.form("stroke_patient_form"):
        patient, mode = render_inputs()
        submitted = st.form_submit_button(
            "Predict risk", type="primary", icon=":material/stethoscope:", key="stroke_predict"
        )
    if submitted:
        prediction = predict(patient, mode)
        remember(prediction)
        render_result(prediction)
    render_model_card()
