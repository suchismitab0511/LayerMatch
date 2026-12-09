import os
from parser.resume_parser import parse_all_resumes
from extractor.jd_extractor import extract_jd_structure
from extractor.candidate_extractor import extract_candidate_structure
from scorer.scorer import calculate_final_score
from ranker.ranker import rank_candidates
from explainer.explainer import explain_candidate
from output_writer.writer import save_results
from rag.chunker import build_jd_queries
from rag.vector_store import ResumeVectorStore
from rag.retriever import embed_queries, shortlist_candidates, gather_evidence
from config import RESUME_DIR, JD_FILE, RAG_TOP_K

def validate_inputs():
    errors = []

    with open(JD_FILE, "r", encoding="utf-8") as f:
        jd_content = f.read().strip()
    if not jd_content:
        errors.append("job_description.txt is empty")

    resume_files = [
        f for f in os.listdir(RESUME_DIR)
        if f.endswith((".pdf", ".docx"))
    ]
    if not resume_files:
        errors.append("No PDF or DOCX files found in data/resumes/")

    if errors:
        print("\nERROR — Cannot proceed:")
        for e in errors:
            print(f"  - {e}")
        exit(1)

    print(f"  Found JD: {len(jd_content)} characters")
    print(f"  Found {len(resume_files)} resume(s)\n")


def main():
    print("\n" + "="*60)
    print("   LAYERMATCH — AI Candidate Ranking Engine (RAG)")
    print("="*60 + "\n")

    print("Validating inputs...")
    validate_inputs()

    print("[1/7] Reading job description...")
    with open(JD_FILE, "r", encoding="utf-8") as f:
        jd_text = f.read()
    jd_data = extract_jd_structure(jd_text)
    if not jd_data:
        print("ERROR — Could not extract job description structure.")
        exit(1)
    print(f"      Job Title: {jd_data.get('job_title', 'Unknown')}")
    print(f"      Required Skills: {len(jd_data.get('required_skills', []))}\n")

    print("[2/7] Parsing resumes...")
    resumes = parse_all_resumes(RESUME_DIR)
    valid_resumes = {k: v for k, v in resumes.items() if v.strip()}
    print()

    print("[3/7] Building / loading resume vector index...")
    store = ResumeVectorStore.build_or_load(valid_resumes)
    queries = build_jd_queries(jd_data, jd_text)
    query_vectors = embed_queries(queries)
    print(f"      JD split into {len(queries)} requirement queries\n")

    print(f"[4/7] Retrieving shortlist (top {RAG_TOP_K})...")
    shortlist = shortlist_candidates(store, queries, query_vectors, top_k=RAG_TOP_K)
    print(f"      {len(shortlist)} of {len(valid_resumes)} candidates shortlisted\n")

    print("[5/7] Extracting candidate profiles + scoring shortlist...")
    scored_candidates = []
    for filename, retrieval_score in shortlist:
        print(f"      Processing: {filename}")
        resume_text = valid_resumes[filename]
        candidate_data = extract_candidate_structure(resume_text)
        if not candidate_data:
            print(f"      Skipping {filename}: extraction failed")
            continue
        evidence = gather_evidence(store, filename, queries, query_vectors)
        scores = calculate_final_score(jd_data, candidate_data, jd_text, resume_text, evidence=evidence)
        scored_candidates.append({
            "filename": filename,
            "name": candidate_data.get("name", "Unknown"),
            "scores": scores,
            "candidate_data": candidate_data,
            "retrieval_score": round(retrieval_score, 4),
            "evidence": evidence,
        })
    print()

    print("[6/7] Ranking candidates...")
    ranked = rank_candidates(scored_candidates)
    print()

    print("[7/7] Generating grounded explanations...")
    for candidate in ranked:
        print(f"      Explaining: {candidate['name']}")
        candidate["explanation"] = explain_candidate(candidate, jd_data)
    print()

    print("Saving results...")
    json_path, csv_path = save_results(ranked, jd_data, retrieval_info={
        "pool_size": len(valid_resumes),
        "shortlisted": len(shortlist),
        "top_k": RAG_TOP_K,
        "chunks_indexed": len(store),
        "jd_queries": len(queries),
    })

    print("\n" + "="*60)
    print("   RANKING COMPLETE")
    print("="*60)
    for candidate in ranked:
        print(f"\n  #{candidate['rank']} {candidate['name']} "
              f"— Score: {candidate['scores']['final_score']}")
        print(f"     {candidate['explanation'][:120]}...")
    print()


if __name__ == "__main__":
    main()
