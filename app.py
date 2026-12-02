"""
AgroVision AI — Smart Agriculture Plant Disease Detection Website
Main Streamlit application entry point.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import importlib
import os

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import streamlit as st

from config import APP_NAME, APP_TAGLINE, APP_VERSION
from modules.styles import apply_agricultural_theme


def _render_selected_page(func_name: str) -> None:
    pages_mod = importlib.import_module("modules.pages")
    getattr(pages_mod, func_name)()


def main() -> None:
    st.set_page_config(
        page_title=f"{APP_NAME} | Smart Agriculture",
        page_icon="🌿",
        layout="wide",
        initial_sidebar_state="auto",
    )

    # Preserve Dark/Light mode selection across navigation and reruns
    if "dark_mode_toggle" not in st.session_state:
        st.session_state["dark_mode_toggle"] = False

    # Inject active Light/Dark agricultural theme immediately
    apply_agricultural_theme(dark_mode=bool(st.session_state["dark_mode_toggle"]))

    # Sidebar Navigation
    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding: 0.4rem 0 1rem 0;">
                <div style="font-size: 1.55rem; font-weight: 800; letter-spacing: -0.02em;">
                    🌿 {APP_NAME}
                </div>
                <div style="font-size: 0.82rem; opacity: 0.85; margin-top: 0.2rem;">
                    {APP_TAGLINE}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        nav_options = {
            "🏠  Dashboard": "render_dashboard",
            "🔬  Disease Detection": "render_disease_detection",
            "🧪  Image Processing": "render_image_processing",
            "📚  Disease Information": "render_disease_information",
            "💬  AI Agronomist Chat": "render_ai_chat",
            "📊  Analytics": "render_analytics",
            "🌱  About": "render_about",
        }

        selected_page = st.radio(
            "Navigation",
            options=list(nav_options.keys()),
            label_visibility="collapsed",
            key="main_nav_page",
        )

        st.divider()
        st.toggle("🌙 Dark Mode", key="dark_mode_toggle")
        st.markdown(
            f"""
            <div style="font-size: 0.82rem; line-height: 1.7;">
                <div style="opacity: 0.7; margin-top: 0.5rem;">Version {APP_VERSION} · PlantVillage</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Render selected page with clean error boundary
    try:
        _render_selected_page(nav_options[selected_page])
    except Exception as exc:
        st.error(f"An unexpected error occurred while rendering this page: {exc}")


if __name__ == "__main__":
    main()
