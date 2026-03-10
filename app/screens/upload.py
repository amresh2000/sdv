"""Screen 1: Upload CSV/Parquet + inline column summary."""

import io
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

DTYPE_COLORS = {
    "numeric": ("#1e40af", "#dbeafe"),      # blue
    "categorical": ("#166534", "#dcfce7"),   # green
    "datetime": ("#581c87", "#f3e8ff"),      # purple
    "boolean": ("#92400e", "#fef3c7"),       # amber
    "text": ("#374151", "#f3f4f6"),          # gray
}


def _badge(dtype: str) -> str:
    color, bg = DTYPE_COLORS.get(dtype, ("#374151", "#f3f4f6"))
    return (
        f'<span style="background:{bg};color:{color};padding:2px 8px;'
        f'border-radius:9999px;font-size:0.75rem;font-weight:600;">{dtype}</span>'
    )


def render():
    st.markdown("## Upload Dataset")
    st.markdown("Upload a CSV or Parquet file to get started.")

    uploaded = st.file_uploader(
        "Choose a file",
        type=["csv", "parquet"],
        label_visibility="collapsed",
    )

    if uploaded is None:
        st.info("Drag and drop a CSV or Parquet file above, or click to browse.")
        return

    # Load dataframe
    try:
        if uploaded.name.endswith(".parquet"):
            df = pd.read_parquet(io.BytesIO(uploaded.read()))
        else:
            df = pd.read_csv(io.BytesIO(uploaded.read()))
    except Exception as e:
        st.error(f"Failed to read file: {e}")
        return

    st.session_state.df = df
    st.session_state.filename = uploaded.name

    # Auto-profile
    if st.session_state.profile is None or st.session_state.filename != uploaded.name:
        with st.spinner("Profiling dataset..."):
            try:
                from sdv_pipeline.core.profiling.profiler import DataProfiler
                st.session_state.profile = DataProfiler().profile_dataset(df)
            except Exception as e:
                st.error(f"Profiling failed: {e}")
                return

    profile = st.session_state.profile

    # ── Stat cards ───────────────────────────────────────────────────────────
    file_kb = uploaded.size / 1024 if hasattr(uploaded, "size") else len(df.to_csv().encode()) / 1024
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            f'<div class="metric-card"><div class="metric-value">{df.shape[0]:,}</div>'
            f'<div class="metric-label">Rows</div></div>',
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f'<div class="metric-card"><div class="metric-value">{df.shape[1]}</div>'
            f'<div class="metric-label">Columns</div></div>',
            unsafe_allow_html=True,
        )
    with col3:
        size_str = f"{file_kb:.1f} KB" if file_kb < 1024 else f"{file_kb/1024:.1f} MB"
        st.markdown(
            f'<div class="metric-card"><div class="metric-value">{size_str}</div>'
            f'<div class="metric-label">File Size</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # ── Column summary table ──────────────────────────────────────────────────
    st.markdown("### Column Summary")
    rows_html = ""
    for col in profile.columns:
        badge = _badge(col.dtype)
        null_pct = f"{col.null_pct * 100:.1f}%"
        rows_html += (
            f"<tr>"
            f"<td style='padding:6px 10px;font-weight:500'>{col.name}</td>"
            f"<td style='padding:6px 10px'>{badge}</td>"
            f"<td style='padding:6px 10px;text-align:right'>{col.unique:,}</td>"
            f"<td style='padding:6px 10px;text-align:right'>{null_pct}</td>"
            f"</tr>"
        )

    table_html = f"""
    <div style="overflow-x:auto;">
    <table style="width:100%;border-collapse:collapse;font-size:0.875rem;">
      <thead>
        <tr style="border-bottom:2px solid #e2e8f0;text-align:left;color:#64748b;font-size:0.75rem;text-transform:uppercase;letter-spacing:0.05em;">
          <th style="padding:8px 10px;">Column</th>
          <th style="padding:8px 10px;">Type</th>
          <th style="padding:8px 10px;text-align:right">Unique</th>
          <th style="padding:8px 10px;text-align:right">Null %</th>
        </tr>
      </thead>
      <tbody>{rows_html}</tbody>
    </table>
    </div>
    """
    st.markdown(table_html, unsafe_allow_html=True)

    st.markdown("---")

    # ── Data preview ─────────────────────────────────────────────────────────
    st.markdown("### Data Preview")
    st.dataframe(df.head(5), use_container_width=True)

    st.markdown("")
    if st.button("Continue →", type="primary", use_container_width=False):
        if st.session_state.num_rows is None:
            st.session_state.num_rows = len(df)
        st.session_state.step = 2
        st.rerun()
