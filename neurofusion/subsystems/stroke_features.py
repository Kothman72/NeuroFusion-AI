"""Shared feature engineering for the clinical stroke pipeline.

Kept in a standalone module (not in the notebook) so the pickled pipeline can be loaded: pickle
stores functions by reference to their module. ``stroke_clinical`` registers this module under the
top-level name ``stroke_features`` that the saved pipeline refers to.
"""
import pandas as pd

NUMERIC_FEATURES = ["age", "avg_glucose_level", "bmi"]
CATEGORICAL_FEATURES = [
    "gender",
    "ever_married",
    "work_type",
    "Residence_type",
    "smoking_status",
]
BINARY_FEATURES = ["hypertension", "heart_disease"]
RAW_FEATURES = [
    "gender",
    "age",
    "hypertension",
    "heart_disease",
    "ever_married",
    "work_type",
    "Residence_type",
    "avg_glucose_level",
    "bmi",
    "smoking_status",
]
ENGINEERED_FLAGS = ["bmi_missing", "high_glucose"]
ENGINEERED_INTERACTIONS = ["age_x_hyp", "age_x_heart"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add clinically motivated features; missing values are kept for the imputers."""
    out = df[RAW_FEATURES].copy()
    out["bmi_missing"] = out["bmi"].isna().astype(int)
    out["smoking_status"] = out["smoking_status"].fillna("unknown").astype(str)
    out["high_glucose"] = (out["avg_glucose_level"] > 140).astype(int)
    out["age_x_hyp"] = out["age"] * out["hypertension"]
    out["age_x_heart"] = out["age"] * out["heart_disease"]
    return out
