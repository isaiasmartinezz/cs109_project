"""
Is It an Outbreak?
A probability game about biosurveillance under uncertainty.
Stanford CS109 Probability Challenge.
"""
import streamlit as st

st.set_page_config(
    page_title="Is It an Outbreak?",
    page_icon="🦠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PAGES = {
    "Game": [
        st.Page("pages/1_Home.py", title="Home", icon="🏠", default=True),
        st.Page("pages/2_Play.py", title="Play", icon="🎮"),
        st.Page("pages/3_Stats.py", title="Stats", icon="📊"),
    ],
    "Reference": [
        st.Page("pages/4_Methodology.py", title="Methodology", icon="📐"),
    ],
    "Digital Immune System": [
        st.Page("pages/5_Digital_Immune_System.py", title="Dashboard", icon="🛡️"),
    ],
    "AI Surveillance Models": [
        st.Page("pages/6_AI_Surveillance_Models.py", title="Outbreak Prediction Model", icon="🤖"),
    ],
}

nav = st.navigation(PAGES)
nav.run()
