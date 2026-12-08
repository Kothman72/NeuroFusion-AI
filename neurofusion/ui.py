import pandas as pd
import streamlit as st

DISCLAIMER = (
    "Research and educational use only. These models are not medical devices and must not "
    "be used for diagnosis or treatment decisions. Do not enter identifiable patient data."
)


def research_warning(text: str = DISCLAIMER) -> None:
    st.warning(text, icon=":material/warning:")


def probability_chart(probabilities, alt: str, percent: bool = False, height: int = 280) -> None:
    """Horizontal bar chart of class probabilities (fractions, or 0-100 values when ``percent``)."""
    series = pd.Series(probabilities, dtype=float)
    if percent:
        data = pd.DataFrame(
            {"Class": series.index, "Probability (%)": (series.values * 100).round(1)}
        )
        st.echarts_chart(
            {
                "dataset": {"source": data},
                "grid": {"left": 90, "right": 40, "top": 10, "bottom": 30},
                "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                "xAxis": {"type": "value", "min": 0, "max": 100, "name": "%"},
                "yAxis": {"type": "category", "inverse": True},
                "series": [
                    {
                        "type": "bar",
                        "encode": {"x": "Probability (%)", "y": "Class"},
                        "label": {"show": True, "position": "right", "formatter": "{@[1]}%"},
                    }
                ],
            },
            height=height,
            alt=alt,
        )
        return
    data = (
        series.rename("Probability")
        .rename_axis("Class")
        .reset_index()
        .sort_values("Probability")
    )
    st.echarts_chart(
        {
            "dataset": {"source": data},
            "grid": {"left": 160, "right": 30},
            "tooltip": {"trigger": "item"},
            "xAxis": {"type": "value", "max": 1, "name": "Probability"},
            "yAxis": {"type": "category"},
            "series": [{"type": "bar", "encode": {"x": "Probability", "y": "Class"}}],
        },
        height=height,
        alt=alt,
    )
