"""Global CSS for the app."""

import streamlit as st

CSS = """
<style>
/* We removed the hardcoded background colors so Streamlit's native Light/Dark mode works */

.nav-title { font-size: 25px; font-weight: 800; color: var(--text-color); margin-bottom: 0; }
.nav-subtitle { color: var(--text-color); opacity: 0.7; font-size: 13px; margin-top: 2px; }
.main-heading { font-size: 32px; font-weight: 800; color: var(--text-color); margin-bottom: 5px; }
.section-description { color: var(--text-color); opacity: 0.7; font-size: 15px; margin-bottom: 25px; }

/* Use native theme background for cards */
.metric-card { 
    background: var(--secondary-background-color); 
    border: 1px solid rgba(128, 128, 128, 0.2); 
    border-radius: 14px;
    padding: 22px; 
    min-height: 125px; 
}
.metric-label { opacity: 0.7; font-size: 14px; }
.metric-value { font-size: 27px; font-weight: 800; margin-top: 8px; color: var(--text-color); }
.metric-note { opacity: 0.5; font-size: 12px; margin-top: 5px; }

.result-card { 
    background: var(--secondary-background-color); 
    border: 1px solid var(--primary-color); 
    border-radius: 16px;
    padding: 28px; 
    text-align: center; 
}
.result-label { opacity: 0.8; font-size: 15px; }
.result-value { color: var(--primary-color); font-size: 38px; font-weight: 800; margin: 10px 0; }
.result-range { color: var(--text-color); font-size: 20px; font-weight: 700; margin: 6px 0 0 0; }

.info-card { 
    background: var(--secondary-background-color); 
    border: 1px solid rgba(128, 128, 128, 0.2); 
    border-radius: 14px; 
    padding: 22px; 
    height: 100%; 
}
.info-card h4 { color: var(--text-color); margin: 0 0 8px 0; }
.info-card p { opacity: 0.8; margin: 0; }

/* FIXED: Force a solid blue background and white text so it works in Light and Dark mode */
.stButton > button, .stFormSubmitButton > button, .stDownloadButton > button {
    background-color: #2563EB !important; 
    color: #FFFFFF !important; 
    border: none;
    border-radius: 9px;
    padding: 10px 22px;
    font-weight: 600;
}
.stButton > button:hover, .stFormSubmitButton > button:hover, .stDownloadButton > button:hover {
    background-color: #1D4ED8 !important; 
    color: #FFFFFF !important;
}

/* Navigation pills */
.st-key-page div[role="radiogroup"] { gap: 10px; }
.st-key-page div[role="radiogroup"] label {
    background: var(--secondary-background-color); 
    border: 1px solid rgba(128, 128, 128, 0.2); 
    border-radius: 9px; 
    padding: 8px 18px;
}
.st-key-page div[role="radiogroup"] label:has(input:checked) {
    border-color: #2563EB;
}

.app-footer { text-align: center; opacity: 0.5; font-size: 12px; padding-top: 35px; }
</style>
"""

def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
