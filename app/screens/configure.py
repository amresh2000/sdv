"""Screen 2: Business rules + minimal generation settings."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

import streamlit as st
from app.pipeline_runner import start_pipeline


def render():
    st.markdown("## Configure Generation")

    left, right = st.columns([3, 2], gap="large")

    with left:
        st.markdown("### Business Rules")
        st.markdown(
            '<p style="color:#64748b;font-size:0.875rem;margin-top:-8px;">'
            "Describe the constraints in plain English, one rule per line."
            "</p>",
            unsafe_allow_html=True,
        )
        rules = st.text_area(
            "Business Rules",
            value=st.session_state.business_rules,
            height=320,
            placeholder=(
                "Example:\n"
                "- transaction_amount must be between 1 and 1000000\n"
                "- status must be one of: pending, approved, rejected\n"
                "- end_date must be greater than start_date"
            ),
            label_visibility="collapsed",
        )
        st.session_state.business_rules = rules

    with right:
        st.markdown("### Settings")

        num_rows = st.number_input(
            "Rows to generate",
            min_value=1,
            max_value=1_000_000,
            value=st.session_state.num_rows or len(st.session_state.df),
            step=1,
            help="Number of synthetic rows to generate.",
        )
        st.session_state.num_rows = int(num_rows)

        seed = st.number_input(
            "Random seed",
            min_value=0,
            max_value=99_999,
            value=st.session_state.seed,
            step=1,
            help="Set for reproducible results.",
        )
        st.session_state.seed = int(seed)

        id_regex = st.text_input(
            "ID Regex Hints (optional)",
            value=st.session_state.id_regex_hints,
            placeholder='e.g. trade_id: "TRD-\\d{6}"',
            help="Optional regex patterns to enforce on ID columns.",
        )
        st.session_state.id_regex_hints = id_regex

        save_artifacts = st.checkbox(
            "Save pipeline artifacts",
            value=st.session_state.save_artifacts,
            help="Save intermediate JSON files to pipeline_artifacts/",
        )
        st.session_state.save_artifacts = save_artifacts

    st.markdown("---")
    col_back, col_spacer, col_go = st.columns([1, 4, 1])

    with col_back:
        if st.button("← Back", use_container_width=True):
            st.session_state.step = 1
            st.rerun()

    with col_go:
        if st.button("Generate Data →", type="primary", use_container_width=True):
            if not st.session_state.business_rules.strip():
                st.error("Please enter at least one business rule.")
            else:
                # Start background pipeline
                import time
                q = start_pipeline(
                    df=st.session_state.df,
                    business_rules=st.session_state.business_rules,
                    num_rows=st.session_state.num_rows,
                    seed=st.session_state.seed,
                    id_regex_hints=st.session_state.id_regex_hints,
                    save_artifacts=st.session_state.save_artifacts,
                )
                st.session_state.run_queue = q
                st.session_state.run_start_time = time.time()
                st.session_state.pipeline_stage = 0
                st.session_state.pipeline_done = False
                st.session_state.run_result = None
                st.session_state.run_error = None
                st.session_state.step = 3
                st.rerun()
