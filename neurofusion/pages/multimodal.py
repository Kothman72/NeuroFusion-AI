"""Multimodal assessment: run any combination of clinical-data and imaging models on one case."""

import json
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from neurofusion import APP_NAME, __version__
from neurofusion.assistant_widget import remember
from neurofusion.results import Prediction
from neurofusion.subsystems import IMAGE_KEYS, MODULES, alzheimer, brain_tumor, epilepsy
from neurofusion.subsystems import stroke_ct, stroke_clinical
from neurofusion.ui import research_warning

RESULTS_KEY = "fusion_results"
IMAGE_TYPES = {
    "alzheimer": ["jpg", "jpeg", "png"],
    "brain_tumor": ["jpg", "jpeg", "png", "bmp"],
    "stroke_ct": ["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
}


def _collect_inputs() -> dict:
    """Draw the input section of every modality; return {module key: payload} for enabled ones."""
    payloads = {}

    st.subheader("Clinical data")
    with st.container(border=True):
        if st.toggle(epilepsy.INFO.title, key="fusion_use_epilepsy",
                     help=epilepsy.INFO.modality):
            payloads["epilepsy"] = epilepsy.render_inputs("fusion_epi_")
    with st.container(border=True):
        if st.toggle(stroke_clinical.INFO.title, key="fusion_use_stroke_clinical",
                     help=stroke_clinical.INFO.modality):
            payloads["stroke_clinical"] = stroke_clinical.render_inputs("fusion_stroke_")

    st.subheader("Imaging")
    columns = st.columns(len(IMAGE_KEYS))
    for column, key in zip(columns, IMAGE_KEYS):
        info = MODULES[key].INFO
        with column, st.container(border=True):
            st.markdown(f"**{info.title}**")
            st.caption(info.modality)
            uploaded = st.file_uploader(
                info.inputs, type=IMAGE_TYPES[key], key=f"fusion_upload_{key}"
            )
            if uploaded is not None:
                st.image(uploaded, width="stretch", caption=uploaded.name)
                payloads[key] = uploaded.getvalue()
    return payloads


def _run(payloads: dict) -> dict:
    results = {}
    for key, payload in payloads.items():
        try:
            if key == "epilepsy":
                results[key] = epilepsy.predict(payload)
            elif key == "stroke_clinical":
                patient, mode = payload
                results[key] = stroke_clinical.predict(patient, mode)
            else:
                results[key] = MODULES[key].predict(payload)
        except Exception as exc:
            results[key] = f"{type(exc).__name__}: {exc}"
    return results


def _summary_table(results: dict) -> pd.DataFrame:
    rows = []
    for key, result in results.items():
        info = MODULES[key].INFO
        if isinstance(result, Prediction):
            rows.append(
                {
                    "Subsystem": info.title,
                    "Modality": info.modality,
                    "Finding": result.label,
                    "Score": f"{result.score:.1%}",
                    "Flag": "Review" if result.flagged else "No finding",
                }
            )
        else:
            rows.append(
                {"Subsystem": info.title, "Modality": info.modality, "Finding": "Error",
                 "Score": "-", "Flag": result}
            )
    return pd.DataFrame(rows)


def _report(results: dict, case_ref: str) -> dict:
    return {
        "application": APP_NAME,
        "version": __version__,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "case_reference": case_ref,
        "disclaimer": "Research use only. Independent model outputs; not a clinical diagnosis.",
        "results": {
            key: (r.to_dict() if isinstance(r, Prediction) else {"error": r})
            for key, r in results.items()
        },
    }


def _report_text(report: dict) -> str:
    lines = [
        f"{report['application']} - multimodal assessment report",
        f"Generated (UTC): {report['generated_utc']}",
        f"Case reference: {report['case_reference'] or '-'}",
        "=" * 60,
    ]
    for result in report["results"].values():
        if "error" in result:
            lines.append(f"ERROR: {result['error']}")
            continue
        lines.append(f"{result['title']}: {result['label']} ({result['score_name']} {result['score']:.1%})")
        for name, value in sorted(result["probabilities"].items(), key=lambda kv: -kv[1])[:5]:
            lines.append(f"    {name}: {value:.1%}")
    lines += ["=" * 60, report["disclaimer"]]
    return "\n".join(lines)


def _show_details(key: str, result: Prediction) -> None:
    if key == "alzheimer":
        alzheimer.inject_css()
        alzheimer.render_card(result)
        alzheimer.render_details(result, "multimodal", show_export=False)
    elif key == "epilepsy":
        epilepsy.render_result(result)
    elif key == "stroke_clinical":
        stroke_clinical.render_result(result)
    elif key == "brain_tumor":
        brain_tumor.render_result(result)
    elif key == "stroke_ct":
        stroke_ct.render_result(result)


def render() -> None:
    st.title("Multimodal Assessment", icon=":material/hub:")
    st.caption(
        "Combine clinical data and imaging for one case. Each enabled model runs independently "
        "and the results are collected in a single report."
    )
    research_warning()

    case_ref = st.text_input(
        "Case reference (optional, non-identifying)", key="fusion_case_ref", max_chars=60
    )
    payloads = _collect_inputs()

    st.divider()
    run = st.button(
        f"Run {len(payloads)} selected analys{'is' if len(payloads) == 1 else 'es'}",
        type="primary",
        icon=":material/play_arrow:",
        disabled=not payloads,
        key="fusion_run",
    )
    if not payloads:
        st.info("Enable a clinical model or upload an image to start.", icon=":material/info:")
    if run:
        with st.spinner("Running models (the first run loads TensorFlow)..."):
            st.session_state[RESULTS_KEY] = _run(payloads)
            for result in st.session_state[RESULTS_KEY].values():
                if isinstance(result, Prediction):  # failed modules are stored as error strings
                    remember(result)
            st.session_state["fusion_case_snapshot"] = case_ref

    results = st.session_state.get(RESULTS_KEY)
    if not results:
        return

    st.header("Combined report")
    flagged = sum(isinstance(r, Prediction) and r.flagged for r in results.values())
    ok = sum(isinstance(r, Prediction) for r in results.values())
    c1, c2 = st.columns(2)
    c1.metric("Analyses completed", f"{ok} / {len(results)}", border=True)
    c2.metric("Flagged for review", flagged, border=True)
    st.dataframe(_summary_table(results), hide_index=True, width="stretch",
                 alt="Summary of each model's finding, score and review flag")

    report = _report(results, st.session_state.get("fusion_case_snapshot", ""))
    left, right = st.columns(2)
    left.download_button("Download report (JSON)", json.dumps(report, indent=2, default=str),
                         file_name="neurofusion_report.json", mime="application/json",
                         icon=":material/download:", key="fusion_dl_json")
    right.download_button("Download report (TXT)", _report_text(report),
                          file_name="neurofusion_report.txt", mime="text/plain",
                          icon=":material/download:", key="fusion_dl_txt")

    st.subheader("Details per subsystem")
    for key, result in results.items():
        with st.expander(MODULES[key].INFO.title, expanded=False):
            if isinstance(result, Prediction):
                _show_details(key, result)
            else:
                st.error(result)
