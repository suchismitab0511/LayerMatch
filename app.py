"""LayerMatch — Streamlit UI.

Run:  streamlit run app.py
"""
import os

import altair as alt
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="LayerMatch", page_icon="🎯", layout="wide")

BAR_COLOR = "#257de0"
SIGNALS = [
    ("semantic", "Semantic", "semantic_score"),
    ("skills", "Skills", "skill_score"),
    ("experience", "Experience", "experience_score"),
    ("education", "Education", "education_score"),
    ("recency", "Recency", "recency_score"),
]

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem;}
      .lm-hero h1 {margin-bottom: 0;}
      .lm-hero p {color: #666; margin-top: .25rem;}
      .lm-passage {border-left: 3px solid #257de0; padding: .4rem .8rem; margin: .3rem 0 .6rem;
                   background: rgba(37,125,224,.06); border-radius: 0 6px 6px 0; font-size: .9rem;}
      .lm-tag {display:inline-block; padding: 1px 8px; border-radius: 10px; font-size: .75rem;
               border: 1px solid rgba(128,128,128,.4); margin-right: 6px;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Settings")

    if not os.getenv("GROQ_API_KEY"):
        key = st.text_input("Groq API key", type="password",
                            help="Not found in .env. Used only for this session.")
        if key:
            os.environ["GROQ_API_KEY"] = key
    if os.getenv("GROQ_API_KEY"):
        st.success("Groq API key loaded", icon="🔑")
    else:
        st.warning("Add a Groq API key to run the pipeline.", icon="🔑")

    from config import RAG_TOP_K, SCORING_WEIGHTS  # safe: no API client created here

    st.subheader("Retrieval")
    top_k = st.slider("Shortlist size (top-K)", 1, 200, RAG_TOP_K,
                      help="Only the top-K candidates from vector search go through LLM extraction.")
    explain = st.toggle("Generate LLM explanations", value=True,
                        help="Turn off to save API calls; ranking still works.")

    st.subheader("Scoring weights")
    st.caption("Weights are normalised to sum to 1 and re-rank results instantly, without new API calls.")
    weights = {
        key: st.slider(label, 0.0, 1.0, float(SCORING_WEIGHTS[key]), 0.05, key=f"w_{key}")
        for key, label, _ in SIGNALS
    }

    st.divider()
    with st.expander("How it works"):
        st.markdown(
            "1. JD → structured requirements (LLM)\n"
            "2. Resumes → section-aware chunks → FAISS index\n"
            "3. Each requirement retrieves its best resume passages\n"
            "4. Top-K candidates are extracted and scored on 5 signals\n"
            "5. Explanations are grounded in the retrieved evidence"
        )


@st.cache_resource(show_spinner="Loading embedding model...")
def load_backend():
    """Import heavy modules once (embedding model + API clients)."""
    from pipeline import run_pipeline, PipelineError
    from parser.resume_parser import extract_from_upload, parse_all_resumes
    from output_writer.writer import build_output, to_json_string, to_csv_string
    return {
        "run_pipeline": run_pipeline, "PipelineError": PipelineError,
        "extract_from_upload": extract_from_upload, "parse_all_resumes": parse_all_resumes,
        "build_output": build_output, "to_json": to_json_string, "to_csv": to_csv_string,
    }


def normalised(w):
    total = sum(w.values())
    return {k: v / total for k, v in w.items()} if total > 0 else w


def reweighted(ranked, w):
    """Recompute final scores and ranks from stored component scores (no LLM calls)."""
    w = normalised(w)
    rows = []
    for c in ranked:
        s = c["scores"]
        final = sum(s[field] * w[key] for key, _, field in SIGNALS)
        rows.append({**c, "live_score": round(final, 4)})
    rows.sort(key=lambda r: r["live_score"], reverse=True)
    for i, r in enumerate(rows, 1):
        r["live_rank"] = i
    return rows


# ---------------------------------------------------------------- header
st.markdown(
    '<div class="lm-hero"><h1>🎯 LayerMatch</h1>'
    "<p>AI candidate ranking with retrieval-augmented generation: semantic matching, "
    "multi-signal scoring and explanations grounded in resume evidence.</p></div>",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------- inputs
from config import JD_FILE, RESUME_DIR

default_jd = ""
if os.path.exists(JD_FILE):
    with open(JD_FILE, encoding="utf-8") as f:
        default_jd = f.read()

local_resumes = [f for f in os.listdir(RESUME_DIR) if f.lower().endswith((".pdf", ".docx"))] \
    if os.path.isdir(RESUME_DIR) else []

col_jd, col_cv = st.columns([1.2, 1], gap="large")
with col_jd:
    st.subheader("📄 Job description")
    jd_text = st.text_area("Paste the job description", value=default_jd, height=320,
                           label_visibility="collapsed")
with col_cv:
    st.subheader("📂 Resumes")
    uploads = st.file_uploader("Upload PDF or DOCX resumes", type=["pdf", "docx"],
                               accept_multiple_files=True)
    use_local = st.checkbox(f"Also include resumes from `{RESUME_DIR}` ({len(local_resumes)} found)",
                            value=not uploads and bool(local_resumes), disabled=not local_resumes)
    n_inputs = len(uploads or []) + (len(local_resumes) if use_local else 0)
    st.caption(f"{n_inputs} resume(s) selected")

can_run = bool(jd_text.strip()) and n_inputs > 0 and bool(os.getenv("GROQ_API_KEY"))
run = st.button("🚀 Rank candidates", type="primary", disabled=not can_run, width="stretch")

# ---------------------------------------------------------------- run
if run:
    backend = load_backend()
    resumes, unreadable = {}, []
    for up in uploads or []:
        text = backend["extract_from_upload"](up.name, up.getvalue())
        if text:
            resumes[up.name] = text
        else:
            unreadable.append(up.name)
    if use_local:
        for name, text in backend["parse_all_resumes"](RESUME_DIR).items():
            if name in resumes:
                continue
            if text.strip():
                resumes[name] = text
            else:
                unreadable.append(name)

    if unreadable:
        st.warning(f"Could not read text from: {', '.join(unreadable)} (scanned or corrupted?)")

    with st.status("Running LayerMatch pipeline...", expanded=True) as status:
        bar = st.progress(0.0)
        from pipeline import TOTAL_STEPS

        def progress(step, message, fraction=None):
            done = (step - 1 + (fraction or 0)) / TOTAL_STEPS
            bar.progress(min(done, 1.0), text=f"Step {step}/{TOTAL_STEPS}: {message}")

        try:
            ranked, jd_data, info = backend["run_pipeline"](
                jd_text, resumes, top_k=top_k, weights=weights, explain=explain, progress=progress
            )
            bar.progress(1.0, text="Done")
            status.update(label=f"Ranked {len(ranked)} candidate(s)", state="complete", expanded=False)
            st.session_state["result"] = {"ranked": ranked, "jd": jd_data, "info": info}
        except backend["PipelineError"] as e:
            status.update(label="Pipeline failed", state="error")
            st.error(str(e))

# ---------------------------------------------------------------- results
result = st.session_state.get("result")
if not result:
    st.info("Add a job description and resumes, then click **Rank candidates**.")
    st.stop()

ranked, jd_data, info = result["ranked"], result["jd"], result["info"]
if not ranked:
    st.warning("No candidates could be scored.")
    st.stop()

view = reweighted(ranked, weights)

st.divider()
st.subheader(f"🏆 Results: {jd_data.get('job_title', 'Unknown role')}")

m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Resumes screened", info["pool_size"])
m2.metric("Shortlisted", info["shortlisted"])
m3.metric("Chunks indexed", info["chunks_indexed"])
m4.metric("JD requirements", info["jd_queries"])
m5.metric("Top score", f"{view[0]['live_score']:.2f}", help=view[0]["name"])
if info.get("extraction_failed"):
    st.caption(f"⚠️ Extraction failed for: {', '.join(info['extraction_failed'])}")

tab_rank, tab_detail, tab_jd, tab_export = st.tabs(
    ["📊 Ranking", "🔍 Candidate details", "📄 Parsed JD", "⬇️ Export"]
)

# ---- Ranking
with tab_rank:
    df = pd.DataFrame([{
        "Rank": r["live_rank"],
        "Candidate": r["name"],
        "File": r["filename"],
        "Final": r["live_score"],
        "Semantic": r["scores"]["semantic_score"],
        "Skills": r["scores"]["skill_score"],
        "Experience": r["scores"]["experience_score"],
        "Education": r["scores"]["education_score"],
        "Retrieval": r.get("retrieval_score", 0.0),
    } for r in view])

    chart = (
        alt.Chart(df)
        .mark_bar(color=BAR_COLOR, cornerRadiusEnd=4, size=18)
        .encode(
            x=alt.X("Final:Q", title="Final score", scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(grid=True, gridOpacity=0.3)),
            y=alt.Y("Candidate:N", sort=alt.EncodingSortField("Final", order="descending"), title=None),
            tooltip=["Rank", "Candidate", alt.Tooltip("Final:Q", format=".3f"),
                     alt.Tooltip("Semantic:Q", format=".2f"), alt.Tooltip("Skills:Q", format=".2f"),
                     alt.Tooltip("Experience:Q", format=".2f"), alt.Tooltip("Education:Q", format=".2f")],
        )
        .properties(height=max(120, 34 * len(df)))
    )
    st.altair_chart(chart, width="stretch")

    progress_col = lambda label: st.column_config.ProgressColumn(label, min_value=0.0, max_value=1.0, format="%.2f")
    st.dataframe(
        df, hide_index=True, width="stretch",
        column_config={
            "Rank": st.column_config.NumberColumn(width="small"),
            "Final": progress_col("Final"),
            "Semantic": progress_col("Semantic"),
            "Skills": progress_col("Skills"),
            "Experience": progress_col("Experience"),
            "Education": progress_col("Education"),
            "Retrieval": st.column_config.NumberColumn(format="%.3f", help="Stage-1 vector search score"),
        },
    )
    st.caption("Ranks reflect the current sidebar weights. Explanations were written at run time.")

# ---- Candidate details
with tab_detail:
    labels = [f"#{r['live_rank']}  {r['name']}  ({r['filename']})" for r in view]
    choice = st.selectbox("Candidate", range(len(view)), format_func=lambda i: labels[i])
    c = view[choice]
    s, cd = c["scores"], c["candidate_data"]

    left, right = st.columns([1, 1.4], gap="large")
    with left:
        st.markdown(f"### #{c['live_rank']} {c['name']}")
        st.metric("Final score", f"{c['live_score']:.3f}")
        for key, label, field in SIGNALS:
            st.progress(float(min(max(s[field], 0), 1)), text=f"{label}: {s[field]:.2f}")
        st.caption(f"Experience: {cd.get('total_experience_years', 0)} yrs · "
                   f"Retrieval score: {c.get('retrieval_score', 0):.3f}")

    with right:
        st.markdown("#### 📝 Recruiter summary")
        st.write(c.get("explanation") or "_Explanations were turned off for this run._")

        required = jd_data.get("required_skills", []) or []
        matched = {m[0]: m for m in s.get("matched_skills", [])}
        st.markdown("#### 🧩 Required skills")
        for req in required:
            if req in matched:
                st.markdown(f"✅ **{req}** → _{matched[req][1]}_ ({matched[req][2]})")
            else:
                st.markdown(f"❌ {req}")

    st.markdown("#### 🔍 Evidence retrieved from the resume")
    st.caption("The best-matching resume passage for each JD requirement (RAG retrieval).")
    reqs = (c.get("evidence") or {}).get("requirements", [])
    if not reqs:
        st.write("No evidence available.")
    for r in sorted(reqs, key=lambda r: r["best_similarity"], reverse=True):
        strength = "🟢 Strong" if r["best_similarity"] >= 0.5 else "🟡 Partial" if r["best_similarity"] >= 0.35 else "🔴 Weak"
        with st.expander(f"{strength} · {r['best_similarity']:.2f} · {r['requirement']}"):
            st.markdown(f'<span class="lm-tag">{r["type"]}</span>', unsafe_allow_html=True)
            for p in r["passages"]:
                st.markdown(
                    f'<div class="lm-passage"><b>{p["section"]}</b> · sim {p["similarity"]:.2f}<br>'
                    f'{p["text"]}</div>', unsafe_allow_html=True)

    with st.expander("Structured profile (LLM-extracted)"):
        st.json(cd)

# ---- Parsed JD
with tab_jd:
    a, b = st.columns(2)
    with a:
        st.markdown(f"**Title:** {jd_data.get('job_title', '-')}")
        st.markdown(f"**Seniority:** {jd_data.get('seniority_level', '-') or '-'}")
        st.markdown(f"**Experience:** {jd_data.get('min_experience_years', 0)}–"
                    f"{jd_data.get('max_experience_years', 0)} yrs")
        st.markdown(f"**Education:** {jd_data.get('education_requirement', '-') or '-'}")
        st.markdown("**Required skills**")
        for x in jd_data.get("required_skills", []):
            st.markdown(f"- {x}")
    with b:
        st.markdown("**Preferred skills**")
        for x in jd_data.get("preferred_skills", []):
            st.markdown(f"- {x}")
        st.markdown("**Responsibilities**")
        for x in jd_data.get("responsibilities", []):
            st.markdown(f"- {x}")

# ---- Export
with tab_export:
    backend = load_backend()
    output = backend["build_output"](ranked, jd_data, info)
    st.write("Download the run's results (scores as computed at run time, with evidence in JSON).")
    d1, d2 = st.columns(2)
    d1.download_button("⬇️ Download JSON", backend["to_json"](output),
                       file_name="layermatch_results.json", mime="application/json",
                       width="stretch")
    d2.download_button("⬇️ Download CSV", backend["to_csv"](output),
                       file_name="layermatch_results.csv", mime="text/csv",
                       width="stretch")
