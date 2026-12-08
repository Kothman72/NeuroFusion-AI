import streamlit as st

from neurofusion.pages import PAGES, home, multimodal, system
from neurofusion.subsystems import MODULES


def build():
    """Create every page and return the grouped navigation structure."""
    PAGES["home"] = st.Page(home.render, title="Home", icon=":material/home:",
                            url_path="home", default=True)
    PAGES["multimodal"] = st.Page(multimodal.render, title="Multimodal Assessment",
                                  icon=":material/hub:", url_path="multimodal")
    for key, module in MODULES.items():
        PAGES[key] = st.Page(module.render, title=module.INFO.title, icon=module.INFO.icon,
                             url_path=module.INFO.url_path)
    PAGES["system"] = st.Page(system.render, title="System & Models",
                              icon=":material/monitor_heart:", url_path="system")
    return {
        "NeuroFusion AI": [PAGES["home"], PAGES["multimodal"]],
        "Detection modules": [PAGES[key] for key in MODULES],
        "System": [PAGES["system"]],
    }
