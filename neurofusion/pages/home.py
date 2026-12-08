import streamlit as st

from neurofusion import APP_NAME, APP_SUBTITLE
from neurofusion.pages import PAGES
from neurofusion.subsystems import MODULES
from neurofusion.ui import research_warning


def render() -> None:
    st.title(f"🧠 {APP_NAME}")
    st.subheader(APP_SUBTITLE)
    research_warning()

    infos = [module.INFO for module in MODULES.values()]
    ml = sum(info.family == "Machine learning" for info in infos)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Integrated subsystems", len(infos), border=True)
    c2.metric("Machine-learning models", ml, border=True)
    c3.metric("Deep-learning models", len(infos) - ml, border=True)
    c4.metric("Models ready", sum(info.model_ready for info in infos), border=True)

    st.markdown(
        "NeuroFusion AI brings five independently developed neurological detection systems "
        "into one application with one shared Python environment. Use a **detection module** "
        "to work with a single model, or the **Multimodal Assessment** to "
        "run clinical data, MRI and CT together for one case and export a combined report."
    )

    st.header("Detection modules")
    columns = st.columns(3)
    for index, info in enumerate(infos):
        with columns[index % 3]:
            with st.container(border=True):
                st.subheader(info.title, anchor=False)
                st.badge(
                    info.family,
                    color="blue" if info.family == "Machine learning" else "violet",
                )
                st.badge(
                    "Model ready" if info.model_ready else "Model missing",
                    color="green" if info.model_ready else "red",
                )
                st.markdown(f"**Condition:** {info.disease}  \n**Modality:** {info.modality}")
                st.caption(f"Model: {info.model}")
                st.caption("Classes: " + ", ".join(info.classes))
                st.page_link(PAGES[info.key], label="Open module", icon=info.icon)

    st.header("How the framework fits together")
    st.markdown(
        """
        | Layer | What it does |
        | --- | --- |
        | **Data modalities** | Tabular clinical features (epilepsy, stroke risk) and imaging (MRI, CT) |
        | **Model families** | Scikit-learn / XGBoost pipelines and Keras CNNs, each loaded lazily on first use |
        | **Unified interface** | Every model returns the same result object, so any combination can be run together |
        | **Late-fusion report** | Independent model outputs are listed side by side and exported as JSON / text |
        | **System health** | One-click end-to-end check that loads every model and runs a real prediction |
        """
    )
    st.info(
        "The combined report places the individual model outputs next to each other. It is not a "
        "jointly trained diagnostic model and is not a clinical decision.",
        icon=":material/info:",
    )
