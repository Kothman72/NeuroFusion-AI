"""System page: environment, model inventory, self-check, and recorded model performance."""

import platform
import sys
from importlib import metadata

import pandas as pd
import streamlit as st

from neurofusion import APP_NAME, __version__, selfcheck
from neurofusion.paths import DATA_DIR, ROOT
from neurofusion.subsystems import MODULES, alzheimer, epilepsy, stroke_clinical

PACKAGES = (
    "streamlit", "numpy", "pandas", "scipy", "scikit-learn", "xgboost", "joblib",
    "tensorflow", "keras", "opencv-python-headless", "pillow", "kaggle", "python-dotenv",
)


def _version(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "not installed"


def _size(path) -> str:
    return f"{path.stat().st_size / 1_048_576:.1f} MB" if path.is_file() else "missing"


def _inventory() -> pd.DataFrame:
    rows = []
    for module in MODULES.values():
        info = module.INFO
        rows.append(
            {
                "Subsystem": info.title,
                "Type": info.family,
                "Model file(s)": ", ".join(p.relative_to(ROOT).as_posix() for p in info.model_files),
                "Size": ", ".join(_size(p) for p in info.model_files),
                "Notebook": "yes" if info.notebook.is_file() else "missing",
                "Status": "Ready" if info.model_ready else "Missing",
            }
        )
    return pd.DataFrame(rows)


def _environment_tab() -> None:
    st.write(
        f"**{APP_NAME} {__version__}** - Python {platform.python_version()} "
        f"({platform.architecture()[0]}, {platform.machine()}) - `{sys.prefix}`"
    )
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    if in_venv:
        st.success("Running inside the shared virtual environment.", icon=":material/check_circle:")
    else:
        st.warning("Not running inside a virtual environment.", icon=":material/warning:")
    st.dataframe(
        pd.DataFrame({"Package": PACKAGES, "Version": [_version(p) for p in PACKAGES]}),
        hide_index=True,
        alt="Installed versions of the packages shared by all subsystems",
    )


def _selfcheck_tab() -> None:
    st.write(
        "Loads every model and runs one real prediction through each subsystem "
        "(tabular models use a default example, image models a synthetic image)."
    )
    if st.button("Run end-to-end self-check", type="primary", icon=":material/health_and_safety:",
                 key="system_selfcheck"):
        with st.spinner("Loading all models..."):
            rows = selfcheck.run_all()
        table = pd.DataFrame(rows)[["title", "ok", "label", "score", "seconds", "error"]]
        st.dataframe(table, hide_index=True, alt="Self-check result for each subsystem")
        if all(r["ok"] for r in rows):
            st.success("All subsystems passed.", icon=":material/check_circle:")
        else:
            st.error("Some subsystems failed; see the error column.")


def _performance_tab() -> None:
    with st.expander("Epilepsy - ML pipeline", expanded=True):
        try:
            epilepsy.render_model_card()
        except FileNotFoundError:
            st.warning("Epilepsy metadata missing.")
    with st.expander("Clinical stroke - ML ensemble"):
        try:
            stroke_clinical.render_model_card()
        except FileNotFoundError:
            st.warning("Stroke metadata missing.")
    with st.expander("Alzheimer MRI - training history"):
        if alzheimer.TRAINING_LOG.is_file():
            log = pd.read_csv(alzheimer.TRAINING_LOG).set_index("epoch")
            st.line_chart(log[["accuracy", "val_accuracy"]])
            st.line_chart(log[["loss", "val_loss"]])
            st.caption(f"Best validation accuracy: {log['val_accuracy'].max():.1%} "
                       f"over {len(log)} epochs.")
        else:
            st.info("No training log available.")
    st.caption(
        "Brain tumor MRI and brain CT models: see their training notebooks for evaluation "
        "(CT validation accuracy 86.6% on 1,775 images)."
    )


def _data_tab() -> None:
    st.write("Datasets bundled with the project and the training notebooks of every subsystem.")
    rows = [
        {"File": p.relative_to(ROOT).as_posix(), "Size": _size(p)}
        for p in sorted(DATA_DIR.rglob("*.csv"))
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True, alt="Bundled dataset files and sizes")
    st.write("**Notebooks**")
    for module in MODULES.values():
        st.markdown(f"- {module.INFO.title}: `{module.INFO.notebook.relative_to(ROOT).as_posix()}`"
                    f" - source: {module.INFO.source}")


def render() -> None:
    st.title("System & Models", icon=":material/monitor_heart:")
    st.dataframe(_inventory(), hide_index=True, width="stretch",
                 alt="Inventory of the model files used by every subsystem")
    env, check, perf, data = st.tabs(["Environment", "Self-check", "Model performance", "Data & notebooks"])
    with env:
        _environment_tab()
    with check:
        _selfcheck_tab()
    with perf:
        _performance_tab()
    with data:
        _data_tab()
