"""NeuroFusion AI - Integrated Multimodal ML and DL Framework for Multi-Neurological Disease
Detection and Classification.

Run with:  streamlit run app.py
"""

import streamlit as st

from neurofusion import APP_NAME
from neurofusion.navigation import build

st.set_page_config(page_title=APP_NAME, page_icon="🧠", layout="wide")

st.navigation(build()).run()
