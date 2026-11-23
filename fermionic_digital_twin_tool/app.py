import streamlit as st

# ------------------------------------------------------------
# Global website configuration
# ------------------------------------------------------------

st.set_page_config(
    page_title="Fermionic Quantum Gas Digital Twin",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------
# Website pages
# ------------------------------------------------------------

overview = st.Page(
    "overview.py",
    title="Overview",
    icon="🏠",
    url_path="",
    default=True,
)

simulator = st.Page(
    "simulator_page.py",
    title="Simulator",
    icon="⚛️",
    url_path="simulator",
)

# ------------------------------------------------------------
# Top navigation
# ------------------------------------------------------------

navigation = st.navigation(
    [overview, simulator],
    position="top",
)

navigation.run()