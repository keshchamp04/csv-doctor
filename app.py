import streamlit as st
import pandas as pd
import sys
import os

# Add backend to path so we can import analyzer
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'backend')))
from analysis.analyzer import analyze, calculate_quality_score, generate_issues, generate_cleaning_script_string
st.set_page_config(layout="wide")

st.title("CSV Doctor")
st.caption("Upload a CSV and get an instant data quality diagnosis")

uploaded_file = st.file_uploader("Upload your CSV", type="csv")

if not uploaded_file:
    st.info("Upload a CSV to get started.")
    st.stop()

# Initialize session state for caching
if "filename" not in st.session_state or st.session_state.filename != uploaded_file.name:
    st.session_state.filename = uploaded_file.name
    with st.spinner("Analyzing..."):
        df = pd.read_csv(uploaded_file)
        # Perform analysis
        report = analyze(df)
        report["quality_score"] = calculate_quality_score(report)
        report["issues"] = generate_issues(report, report["quality_score"])
        
        st.session_state.df = df
        st.session_state.report = report

report = st.session_state.report

# Quality score
st.metric("Quality Score", f"{report['quality_score']}/100")

# Quick stats
cols = st.columns(4)
cols[0].metric("Rows", report["shape"]["rows"])
cols[1].metric("Columns", report["shape"]["columns"])
cols[2].metric("Missing %", f"{report['missing']['overall_pct']:.2f}%")
cols[3].metric("Duplicates", report["duplicates"]["count"])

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

# Download button
script_content = generate_cleaning_script_string(report)
st.download_button(
    "Download Cleaning Script",
    data=script_content,
    file_name="cleaning_script.py",
    mime="text/x-python"
)
