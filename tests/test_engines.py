"""Prediction engines of all five subsystems, loaded from the bundled model files."""

import math

import pytest

from neurofusion import selfcheck
from neurofusion.subsystems import MODULES, epilepsy, stroke_clinical


@pytest.mark.parametrize("key", list(MODULES))
def test_model_files_are_present(key):
    assert MODULES[key].INFO.model_ready


@pytest.mark.parametrize("key", list(MODULES))
def test_prediction_is_a_valid_distribution(key):
    prediction = selfcheck.check(key)
    assert prediction.module == key
    assert math.isclose(sum(prediction.probabilities.values()), 1.0, abs_tol=1e-3)
    assert 0.0 <= prediction.score <= 1.0
    assert prediction.label


def test_epilepsy_classes_match_metadata():
    prediction = selfcheck.check("epilepsy")
    assert set(prediction.probabilities) == set(epilepsy.INFO.classes)


def test_epilepsy_pipeline_accepts_missing_and_unseen_values():
    values = epilepsy.default_values()
    values["Age"] = float("nan")
    values["Gender"] = "unseen_category"
    assert epilepsy.predict(values).label in epilepsy.INFO.classes


def test_stroke_high_sensitivity_threshold_is_lower_than_balanced():
    patient = stroke_clinical.default_patient()
    balanced = stroke_clinical.predict(patient, "Balanced")
    sensitive = stroke_clinical.predict(patient, "High sensitivity")
    assert sensitive.details["threshold"] < balanced.details["threshold"]
    assert balanced.score == sensitive.score


def test_stroke_risk_increases_with_age_and_hypertension():
    young = stroke_clinical.default_patient() | {"age": 30.0}
    old = stroke_clinical.default_patient() | {"age": 78.0, "hypertension": 1}
    assert stroke_clinical.predict(old).score > stroke_clinical.predict(young).score


def test_unreadable_ct_image_is_rejected():
    from neurofusion.subsystems import stroke_ct

    with pytest.raises(ValueError):
        stroke_ct.predict(b"not an image")
