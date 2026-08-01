"""
Streamlit frontend for the AI Resume Reviewer.
Calls the FastAPI backend (must be running separately via `uvicorn api:app`).
"""

import streamlit as st
import requests
from report_generator import generate_pdf_report

API_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="AI Resume Reviewer", layout="wide")
st.title("AI Resume Reviewer")
st.caption("DeepSeek-R1 + RAG -- runs entirely locally, no data leaves your machine.")

# --- Session state to hold results across reruns ---
if "upload_data" not in st.session_state:
    st.session_state.upload_data = None
if "analyze_data" not in st.session_state:
    st.session_state.analyze_data = None


# --- Sidebar: settings ---
with st.sidebar:
    st.header("Settings")
    max_bullets = st.slider(
        "Max bullets to rewrite",
        min_value=1, max_value=20, value=5,
        help="Rewriting each bullet requires a separate LLM call. Lower this "
             "while testing to get faster results; raise it for a full review.",
    )
    st.info(
        "Each analysis makes several real LLM calls to a locally-running "
        "model. Expect this to take anywhere from under a minute to several "
        "minutes depending on your hardware and how many bullets are rewritten."
    )


# --- Step 1: Upload resume ---
st.subheader("1. Upload your resume")
uploaded_file = st.file_uploader("PDF only", type=["pdf"])

if uploaded_file and st.button("Parse resume"):
    with st.spinner("Extracting text and sections..."):
        try:
            response = requests.post(
                f"{API_URL}/upload",
                files={"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")},
            )
            response.raise_for_status()
            st.session_state.upload_data = response.json()
            st.session_state.analyze_data = None  # clear any previous analysis
        except requests.exceptions.RequestException as e:
            st.error(f"Could not reach the API. Is `uvicorn api:app --reload` running? Error: {e}")

if st.session_state.upload_data:
    data = st.session_state.upload_data
    if data["warning"]:
        st.warning(data["warning"])
    st.success(f"Extracted {len(data['bullets'])} bullets (method: {data['extraction_method']})")
    with st.expander("View extracted bullets"):
        for b in data["bullets"]:
            st.write(f"- {b}")


# --- Step 2: Optional job description ---
st.subheader("2. Job description (optional)")
job_description = st.text_area(
    "Paste a job posting to get a gap analysis against specific requirements. "
    "Leave blank to only get bullet-rewriting suggestions.",
    height=200,
)


# --- Step 3: Run analysis ---
st.subheader("3. Run analysis")
if st.session_state.upload_data and st.button("Analyze", type="primary"):
    bullets_to_send = st.session_state.upload_data["bullets"][:max_bullets]
    with st.spinner(f"Analyzing {len(bullets_to_send)} bullet(s)... this can take a while, please be patient."):
        try:
            response = requests.post(
                f"{API_URL}/analyze",
                json={
                    "resume_bullets": bullets_to_send,
                    "job_description": job_description if job_description.strip() else None,
                },
                timeout=2000,  # kept above llm_engine's client-side 1800s timeout, so that fires first with more useful error info
            )
            response.raise_for_status()
            st.session_state.analyze_data = response.json()
        except requests.exceptions.RequestException as e:
            st.error(f"Analysis failed. Error: {e}")

elif not st.session_state.upload_data:
    st.caption("Upload and parse a resume first.")


# --- Results ---
if st.session_state.analyze_data:
    data = st.session_state.analyze_data
    st.subheader("Results")

    summary = data["summary"]
    fit_score = summary.get("resume_fit_score")
    if fit_score is not None:
        st.metric("Resume Fit Score", f"{fit_score}%")
        st.caption(
            "This is our own heuristic (requirement coverage + bullet quality), "
            "NOT a real ATS score -- actual applicant tracking systems use "
            "proprietary algorithms we have no visibility into."
        )

    if data["requirement_judgments"]:
        col1, col2, col3 = st.columns(3)
        col1.metric("Fully addressed", summary.get("requirements_yes", 0))
        col2.metric("Partially addressed", summary.get("requirements_partial", 0))
        col3.metric("Gaps", summary.get("requirements_no", 0))

        st.markdown("#### Job requirement analysis")
        for j in data["requirement_judgments"]:
            icon = {"yes": "\u2705", "partial": "\U0001F7E1", "no": "\u274C"}[j["match"]]
            with st.expander(f"{icon} {j['requirement']}"):
                st.write(j["reasoning"] or "_No reasoning provided._")
                if j["evidence"]:
                    st.caption(f"Evidence: {j['evidence']}")

    st.markdown("#### Bullet rewrites")
    st.caption(
        f"{data['summary'].get('bullets_rewritten', '?')} bullet(s) sent for rewriting, "
        f"{data['summary'].get('bullets_already_strong', '?')} already strong and left as-is."
    )
    for r in data["bullet_rewrites"]:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**Original**")
            st.write(r["original"])
        with col2:
            st.markdown("**Improved**")
            st.write(r["improved"])
        if r["applied_advice"]:
            st.caption(f"Applied advice: {r['applied_advice']}")
        st.divider()

    st.divider()
    pdf_bytes = generate_pdf_report(data)
    st.download_button(
        label="Download PDF Report",
        data=pdf_bytes,
        file_name="resume_analysis_report.pdf",
        mime="application/pdf",
    )
