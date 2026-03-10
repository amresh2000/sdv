"""Streamlit entry point — page dispatch and CSS injection."""

import sys
from pathlib import Path

import streamlit as st

# Make project root and src importable
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from app.state import init_state

st.set_page_config(
    page_title="Synthetic Data Generator",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject custom CSS
css_path = Path(__file__).parent / "style.css"
with open(css_path) as f:
    st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

init_state()

# ── Sidebar step indicator ────────────────────────────────────────────────────
STEPS = [
    (1, "Upload"),
    (2, "Configure"),
    (3, "Running"),
    (4, "Results"),
]


def _step_state(step_num: int, current: int) -> str:
    if step_num < current:
        return "done"
    elif step_num == current:
        return "active"
    return "pending"


with st.sidebar:
    st.markdown("### Synthetic Data Pipeline")
    st.markdown("")
    current_step = st.session_state.step
    for step_num, label in STEPS:
        state = _step_state(step_num, current_step)
        st.markdown(
            f'<div style="display:flex;align-items:center;margin-bottom:12px;">'
            f'<span class="step-circle {state}">{step_num}</span>'
            f'<span class="step-label {state}">{label}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown(
        '<p style="color:#94a3b8;font-size:0.75rem;">Powered by AWS Bedrock · SDV</p>',
        unsafe_allow_html=True,
    )

# ── Page dispatch ─────────────────────────────────────────────────────────────
step = st.session_state.step

if step == 1:
    from app.screens.upload import render
    render()
elif step == 2:
    from app.screens.configure import render
    render()
elif step == 3:
    from app.screens.running import render
    render()
elif step == 4:
    from app.screens.results import render
    render()
