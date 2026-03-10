"""Session state keys and initialization."""

import streamlit as st

STATE_KEYS = {
    "step": 1,
    "df": None,
    "filename": None,
    "profile": None,
    "business_rules": "",
    "num_rows": None,
    "seed": 42,
    "id_regex_hints": "",
    "save_artifacts": True,
    "run_queue": None,
    "run_start_time": None,
    "run_result": None,
    "run_error": None,
    "pipeline_stage": 0,
    "pipeline_done": False,
}


def init_state():
    """Initialize session state with defaults."""
    for key, default in STATE_KEYS.items():
        if key not in st.session_state:
            st.session_state[key] = default


def reset_state():
    """Reset all state back to defaults."""
    for key, default in STATE_KEYS.items():
        st.session_state[key] = default
