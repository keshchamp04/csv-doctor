import streamlit as st
import pandas as pd
import sys
import os

# Add backend to path so we can import analyzer
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'backend')))
from analysis.analyzer import analyze, calculate_quality_score, generate_issues, generate_cleaning_script_string
st.set_page_config(layout="wide")

st.title("CSV Doctor")

uploaded_file = st.file_uploader("Upload your CSV", type="csv")

if uploaded_file is not None:
    if not uploaded_file.name.lower().endswith(".csv"):
        st.error("⚠️ Please upload a valid CSV file (.csv extension required).")
        st.stop()
    
    try:
        # Quick validation read — just to catch malformed/corrupted files early
        pd.read_csv(uploaded_file)
        uploaded_file.seek(0)  # reset pointer so the real analysis step can read it again later
    except Exception:
        st.error("⚠️ This file couldn't be read as a CSV. Please check the file and try again.")
        st.stop()

if not uploaded_file:
    st.markdown("""
    CSV Doctor helps you clean your data efficiently.
    - **Analyze**: Get a quality score and data profile.
    - **Flag Issues**: Identify missing values, duplicates, and format errors.
    - **Clean**: Generate a custom Python script to fix your data.
    """)
    st.info("Upload a CSV to get started.")
    st.stop()

# Show file info
st.write(f"📄 {uploaded_file.name} ({uploaded_file.size / 1024:.1f} KB)")

# Initialize session state for analysis tracking
if "filename" not in st.session_state or st.session_state.filename != uploaded_file.name:
    st.session_state.filename = uploaded_file.name
    st.session_state.analyzed = False

# Analysis button
if st.button("Analyze CSV"):
    st.session_state.analyzed = True

if st.session_state.analyzed and st.session_state.filename == uploaded_file.name:
    # Only re-analyze if not already cached for this file
    if st.session_state.get("report_filename") != uploaded_file.name:
        with st.spinner("Analyzing..."):
            df = pd.read_csv(uploaded_file)
            # Perform analysis
            report = analyze(df)
            report["quality_score"] = calculate_quality_score(report)
            report["issues"] = generate_issues(report, report["quality_score"])
            
            st.session_state.df = df
            st.session_state.report = report
            st.session_state.report_filename = uploaded_file.name
    
    report = st.session_state.report

    # Quality score
    st.metric("Quality Score", f"{report['quality_score']}/100")
    st.progress(report["quality_score"] / 100)
    
    score = report["quality_score"]
    if score >= 80:
        st.success("Good quality")
    elif score >= 50:
        st.warning("Needs attention")
    else:
        st.error("Poor quality")
    
    st.divider()

    # Quick stats
    cols = st.columns(4)
    cols[0].metric("Rows", report["shape"]["rows"])
    cols[1].metric("Columns", report["shape"]["columns"])
    cols[2].metric("Missing %", f"{report['missing']['overall_pct']:.2f}%")
    cols[3].metric("Duplicates", report["duplicates"]["count"])
    
    st.divider()

    # Issues section
    st.subheader("Issues Found")
    
    # Organize issues
    high = [i for i in report["issues"] if i["severity"] == "high"]
    medium = [i for i in report["issues"] if i["severity"] == "medium"]
    low = [i for i in report["issues"] if i["severity"] == "low"]
    
    if high:
        with st.expander(f"🔴 High Severity ({len(high)})", expanded=True):
            for issue in high:
                st.write(f"**{issue['factor']}** — {issue['message']}")
    if medium:
        with st.expander(f"🟡 Medium Severity ({len(medium)})", expanded=False):
            for issue in medium:
                st.write(f"**{issue['factor']}** — {issue['message']}")
    if low:
        with st.expander(f"🟢 Low Severity ({len(low)})", expanded=False):
            for issue in low:
                st.write(f"**{issue['factor']}** — {issue['message']}")
    
    if not (high or medium or low):
        st.success("No issues found!")
    
    st.divider()

    # Download button
    script_content = generate_cleaning_script_string(report)
    st.download_button(
        "Download Cleaning Script",
        data=script_content,
        file_name="cleaning_script.py",
        mime="text/x-python"
    )

