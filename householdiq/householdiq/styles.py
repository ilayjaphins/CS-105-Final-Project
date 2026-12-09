"""Global CSS for the app."""

import streamlit as st

CSS = """
<style>
.stApp { background-color: #F7F9FC; color: #1E293B; }
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1250px; }

.nav-title { font-size: 25px; font-weight: 800; color: #163A63; margin-bottom: 0; }
.nav-subtitle { color: #64748B; font-size: 13px; margin-top: 2px; }
.main-heading { font-size: 32px; font-weight: 800; color: #163A63; margin-bottom: 5px; }
.section-description { color: #64748B; font-size: 15px; margin-bottom: 25px; }

.metric-card { background: white; border: 1px solid #E2E8F0; border-radius: 14px;
               padding: 22px; min-height: 125px; }
.metric-label { color: #64748B; font-size: 14px; }
.metric-value { color: #163A63; font-size: 27px; font-weight: 800; margin-top: 8px; }
.metric-note { color: #64748B; font-size: 12px; margin-top: 5px; }

.result-card { background: #EFF6FF; border: 1px solid #BFDBFE; border-radius: 16px;
               padding: 28px; text-align: center; }
.result-label { color: #475569; font-size: 15px; }
.result-value { color: #1D4ED8; font-size: 38px; font-weight: 800; margin: 10px 0; }
.result-range { color: #163A63; font-size: 20px; font-weight: 700; margin: 6px 0 0 0; }

.info-card { background: white; border: 1px solid #E2E8F0; border-radius: 14px;
             padding: 22px; height: 100%; }
.info-card h4 { color: #163A63; margin: 0 0 8px 0; }
.info-card p { color: #475569; margin: 0; }

.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
    background-color: #2563EB; color: white; border: none; border-radius: 9px;
    padding: 10px 22px; font-weight: 600;
}
.stButton > button:hover, .stFormSubmitButton > button:hover,
.stDownloadButton > button:hover { background-color: #1D4ED8; color: white; }

/* Navigation pills (only the radio with key="page") */
.st-key-page div[role="radiogroup"] { gap: 10px; }
.st-key-page div[role="radiogroup"] label {
    background: white; border: 1px solid #E2E8F0; border-radius: 9px; padding: 8px 18px;
}
.st-key-page div[role="radiogroup"] label:has(input:checked) {
    background: #EFF6FF; border-color: #2563EB;
}

.app-footer { text-align: center; color: #64748B; font-size: 12px; padding-top: 35px; }
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)