"""HouseholdIQ — Streamlit entry point."""

import streamlit as st

from householdiq import config
from householdiq.loaders import load_assets
from householdiq.schema import ArtifactError
from householdiq.styles import inject_css
from householdiq.ui import footer

from householdiq.views import about, batch, home, performance, prediction

st.set_page_config(
    page_title="Household Income Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)

inject_css()

if "page" not in st.session_state:
    st.session_state["page"] = config.PAGE_HOME

nav_col1, nav_col2 = st.columns([1.2, 2.8])

with nav_col1:
    st.markdown(
        f'<div class="nav-title">{config.APP_NAME}</div>'
        f'<div class="nav-subtitle">{config.APP_TAGLINE}</div>',
        unsafe_allow_html=True,
    )

with nav_col2:
    page = st.radio(
        "Navigation",
        config.PAGES,
        horizontal=True,
        label_visibility="collapsed",
        key="page",
    )

st.divider()

try:
    assets = load_assets()
except ArtifactError as exc:
    st.error(str(exc))
    st.stop()
except Exception as exc:  # noqa: BLE001
    st.error("The model could not be loaded.")
    st.exception(exc)
    st.stop()

if page == config.PAGE_HOME:
    home.render(assets)
elif page == config.PAGE_PREDICT:
    prediction.render(assets)
elif page == config.PAGE_BATCH:
    batch.render(assets)
elif page == config.PAGE_PERFORMANCE:
    performance.render(assets)
elif page == config.PAGE_ABOUT:
    about.render(assets)

footer()