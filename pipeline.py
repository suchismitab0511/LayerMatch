"""Shared RAG ranking pipeline used by both the CLI (main.py) and the Streamlit UI (app.py)."""
from extractor.jd_extractor import extract_jd_structure
from extractor.candidate_extractor import extract_candidate_structure
from scorer.scorer import calculate_final_score
from ranker.ranker import rank_candidates
from explainer.explainer import explain_candidate
from rag.chunker import build_jd_queries
from rag.vector_store import ResumeVectorStore
from rag.retriever import embed_queries, shortlist_candidates, gather_evidence
from config import RAG_TOP_K

TOTAL_STEPS = 6


class PipelineError(Exception):
    pass


def _noop(step, message, fraction=None):
    pass


def run_pipeline(jd_text, resumes, top_k=RAG_TOP_K, weights=None, explain=True, progress=_noop):
    """Rank resumes against a job description.

    resumes:  {candidate_id (filename): resume_text}
    weights:  optional override of config.SCORING_WEIGHTS
    progress: callback(step:int, message:str, fraction:float|None) for UIs/logging

    Returns (ranked_candidates, jd_data, retrieval_info).
    """
    resumes = {k: v for k, v in resumes.items() if v and v.strip()}
    if not jd_text.strip():
        raise PipelineError("Job description is empty.")
    if not resumes:
        raise PipelineError("No readable resumes were provided.")

    progress(1, "Extracting job description structure...")
    jd_data = extract_jd_structure(jd_text)
    if not jd_data:
        raise PipelineError("Could not extract the job description (LLM call failed). Check GROQ_API_KEY.")

    progress(2, f"Indexing {len(resumes)} resume(s)...")
    store = ResumeVectorStore.build_or_load(resumes)
    queries = build_jd_queries(jd_data, jd_text)
    query_vectors = embed_queries(queries)

    progress(3, f"Retrieving top {top_k} candidates...")
    shortlist = shortlist_candidates(store, queries, query_vectors, top_k=top_k)

    scored = []
    skipped = []
    for i, (cid, retrieval_score) in enumerate(shortlist):
        progress(4, f"Extracting + scoring {cid}", i / max(len(shortlist), 1))
        resume_text = resumes[cid]
        candidate_data = extract_candidate_structure(resume_text)
        if not candidate_data:
            skipped.append(cid)
            continue
        evidence = gather_evidence(store, cid, queries, query_vectors)
        scores = calculate_final_score(
            jd_data, candidate_data, jd_text, resume_text, evidence=evidence, weights=weights
        )
        scored.append({
            "filename": cid,
            "name": candidate_data.get("name") or "Unknown",
            "scores": scores,
            "candidate_data": candidate_data,
            "retrieval_score": round(retrieval_score, 4),
            "evidence": evidence,
        })

    progress(5, "Ranking candidates...")
    ranked = rank_candidates(scored)

    if explain:
        for i, candidate in enumerate(ranked):
            progress(6, f"Explaining {candidate['name']}", i / max(len(ranked), 1))
            candidate["explanation"] = explain_candidate(candidate, jd_data)

    retrieval_info = {
        "pool_size": len(resumes),
        "shortlisted": len(shortlist),
        "top_k": top_k,
        "chunks_indexed": len(store),
        "jd_queries": len(queries),
        "extraction_failed": skipped,
    }
    return ranked, jd_data, retrieval_info
