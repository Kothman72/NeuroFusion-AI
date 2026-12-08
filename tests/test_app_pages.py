"""Headless render tests for every page of the unified app."""

import pytest
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT_APP = str(Path(__file__).resolve().parent.parent / "app.py")


def _run_page(module_path: str) -> AppTest:
    script = f"import importlib\nimportlib.import_module('{module_path}').render()\n"
    return AppTest.from_string(script, default_timeout=180).run()


def test_full_app_renders_home_with_navigation():
    at = AppTest.from_file(ROOT_APP, default_timeout=180).run()
    assert not at.exception
    assert any("NeuroFusion AI" in t.value for t in at.title)


@pytest.mark.parametrize(
    "module_path",
    [
        "neurofusion.pages.multimodal",
        "neurofusion.pages.system",
        "neurofusion.subsystems.epilepsy",
        "neurofusion.subsystems.stroke_clinical",
        "neurofusion.subsystems.alzheimer",
        "neurofusion.subsystems.brain_tumor",
    ],
)
def test_page_renders_without_error(module_path):
    at = _run_page(module_path)
    assert not at.exception, at.exception


def test_epilepsy_form_submits_and_shows_result():
    at = _run_page("neurofusion.subsystems.epilepsy")
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert any(m.label == "Predicted class" for m in at.metric)


def test_stroke_form_submits_and_shows_risk():
    at = _run_page("neurofusion.subsystems.stroke_clinical")
    at.button[0].click().run()
    assert not at.exception, at.exception
    assert any(m.label == "Estimated stroke risk" for m in at.metric)
