"""Screen 4: Results — preview, metrics, downloads."""

import io
import json
import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

import streamlit as st


def render():
    result = st.session_state.run_result
    if result is None:
        st.error("No results available.")
        return

    synthetic_df = result["synthetic_data"]
    meta = result.get("metadata", {})
    compilation = result.get("compilation_summary", {})
    processing = result.get("processing_report", {})
    compliance = result.get("compliance_metrics", {})

    # ── Success banner ────────────────────────────────────────────────────────
    elapsed = int(time.time() - (st.session_state.run_start_time or time.time()))
    elapsed_str = f"{elapsed // 60}m {elapsed % 60}s" if elapsed >= 60 else f"{elapsed}s"
    n_rows = len(synthetic_df)
    st.success(f"✓ {n_rows:,} rows generated in {elapsed_str}")

    # ── Metric cards ──────────────────────────────────────────────────────────
    shape_match = "✓ Match" if compliance.get("shape_match") else "✗ Mismatch"
    col_match = "✓ Match" if compliance.get("column_match") else "✗ Mismatch"
    constraints_applied = compilation.get("sdv_constraints", 0) + compilation.get("programmable_constraints", 0) + compilation.get("post_processing_actions", 0)
    total_repairs = processing.get("total_repairs", 0)

    c1, c2, c3, c4 = st.columns(4)
    for col, label, value in [
        (c1, "Shape Match", shape_match),
        (c2, "Column Match", col_match),
        (c3, "Constraints Applied", str(constraints_applied)),
        (c4, "Total Repairs", f"{total_repairs:,}"),
    ]:
        with col:
            st.markdown(
                f'<div class="metric-card"><div class="metric-value">{value}</div>'
                f'<div class="metric-label">{label}</div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("---")

    # ── Tabs ──────────────────────────────────────────────────────────────────
    tab_preview, tab_constraints = st.tabs(["Data Preview", "Constraints"])

    with tab_preview:
        st.dataframe(synthetic_df.head(100), use_container_width=True)

    with tab_constraints:
        sdv_list = compilation.get("sdv_constraints_list", [])
        prog_list = compilation.get("programmable_constraints_list", [])
        pp_list = compilation.get("post_processing_list", [])

        rows = []
        for c in sdv_list:
            rows.append({"Constraint": c, "Category": "SDV"})
        for c in prog_list:
            rows.append({"Constraint": c, "Category": "Programmable"})
        for c in pp_list:
            rows.append({"Constraint": c, "Category": "Post-Processing"})

        if rows:
            import pandas as pd
            st.dataframe(pd.DataFrame(rows), use_container_width=True)
        else:
            st.info("No constraint details available.")

    st.markdown("---")

    # ── Downloads ─────────────────────────────────────────────────────────────
    col_csv, col_json, col_spacer, col_reset = st.columns([1, 1, 3, 1])

    with col_csv:
        csv_bytes = synthetic_df.to_csv(index=False).encode()
        st.download_button(
            "Download CSV",
            data=csv_bytes,
            file_name="synthetic_data.csv",
            mime="text/csv",
            use_container_width=True,
        )

    with col_json:
        report_dict = {
            "metadata": meta,
            "compilation_summary": compilation,
            "processing_report": processing,
            "compliance_metrics": {
                k: v for k, v in compliance.items()
                if k not in ("null_patterns", "data_types", "basic_stats")
            },
        }
        json_bytes = json.dumps(report_dict, indent=2, default=str).encode()
        st.download_button(
            "Download Report",
            data=json_bytes,
            file_name="pipeline_report.json",
            mime="application/json",
            use_container_width=True,
        )

    with col_reset:
        if st.button("Start Over", use_container_width=True):
            from app.state import reset_state
            reset_state()
            st.rerun()
