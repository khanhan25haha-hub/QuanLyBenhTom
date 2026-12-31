"""Native vertical range handles, beside the ROI preview, with no external JS."""
from pathlib import Path
import streamlit as st
import streamlit.components.v1 as components

_component = components.declare_component("shrimp_vertical_range", path=str(Path(__file__).resolve().parents[1] / "assets/vertical_range"))


def vertical_range(height, aspect_ratio=None):
    previous = tuple(st.session_state.get("pixel_vertical", (0, 100)))
    value = _component(value=list(previous), height=height, aspect_ratio=aspect_ratio, default=list(previous), key="pixel_vertical_control")
    try:
        low, high = [int(x) for x in value]
        if not 0 <= low < high <= 100 or high - low < 4:
            raise ValueError("Invalid vertical range")
    except (TypeError, ValueError):
        low, high = previous
    st.session_state["pixel_vertical"] = (low, high)
    return low, high
