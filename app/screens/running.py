"""Screen 3: Live stage progress while pipeline runs."""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

import time
import streamlit as st
from app.pipeline_runner import drain_queue

STAGES = [
    (1, "Data Profiling"),
    (2, "SDV Metadata Detection"),
    (3, "LLM Constraint Generation"),
    (4, "Constraint Compilation"),
    (5, "Enhanced Metadata Application"),
    (6, "SDV Synthesis"),
    (7, "Post-Processing"),
    (8, "Final Output"),
]

# Progress % after each stage completes
STAGE_PROGRESS = {0: 0, 1: 8, 2: 15, 3: 25, 4: 40, 5: 50, 6: 85, 7: 95, 8: 100}

ETA_HINTS = {
    3: "~20–40s — LLM generating constraints",
    6: "~15–60s — SDV fitting and sampling",
}


def _stage_icon(stage_num: int, current_stage: int) -> str:
    if stage_num < current_stage:
        return "✓"
    elif stage_num == current_stage:
        return "⟳"
    return "·"


def _stage_class(stage_num: int, current_stage: int) -> str:
    if stage_num < current_stage:
        return "stage-done"
    elif stage_num == current_stage:
        return "stage-active"
    return "stage-pending"


def render():
    # ── Drain queue for new events ────────────────────────────────────────────
    q = st.session_state.run_queue
    if q is not None:
        events = drain_queue(q)
        for event in events:
            if event["type"] == "stage":
                st.session_state.pipeline_stage = event["stage"]
            elif event["type"] == "result":
                st.session_state.run_result = event["data"]
                st.session_state.pipeline_stage = 8
                st.session_state.pipeline_done = True
            elif event["type"] == "error":
                st.session_state.run_error = event["message"]
                st.session_state.pipeline_done = True

    # ── Error state ───────────────────────────────────────────────────────────
    if st.session_state.run_error:
        st.error(f"Pipeline failed: {st.session_state.run_error}")
        if st.button("← Back to Configure"):
            st.session_state.step = 2
            st.session_state.run_error = None
            st.rerun()
        return

    # ── Success → auto-navigate ───────────────────────────────────────────────
    if st.session_state.pipeline_done and st.session_state.run_result is not None:
        st.session_state.step = 4
        st.rerun()
        return

    # ── Running UI ────────────────────────────────────────────────────────────
    current_stage = st.session_state.pipeline_stage
    elapsed = int(time.time() - (st.session_state.run_start_time or time.time()))
    elapsed_str = f"{elapsed // 60}m {elapsed % 60}s" if elapsed >= 60 else f"{elapsed}s"

    st.markdown(f"## Generating Synthetic Data…")
    st.markdown(
        f'<p style="color:#64748b;">Elapsed: <strong>{elapsed_str}</strong></p>',
        unsafe_allow_html=True,
    )

    # Progress bar
    pct = STAGE_PROGRESS.get(current_stage, 0)
    st.progress(pct / 100)

    st.markdown("")

    # Stage rows
    for stage_num, stage_name in STAGES:
        icon = _stage_icon(stage_num, current_stage)
        css_class = _stage_class(stage_num, current_stage)
        eta = ETA_HINTS.get(stage_num, "") if stage_num == current_stage else ""
        eta_html = f' <span style="color:#64748b;font-size:0.8rem;margin-left:8px;">{eta}</span>' if eta else ""

        st.markdown(
            f'<div class="stage-row {css_class}">'
            f'<span class="stage-icon">{icon}</span>'
            f'<span class="stage-name">Stage {stage_num}: {stage_name}</span>'
            f'{eta_html}'
            f'</div>',
            unsafe_allow_html=True,
        )

    # Auto-refresh every 2s while running
    time.sleep(2)
    st.rerun()
