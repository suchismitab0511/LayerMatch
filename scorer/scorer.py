import numpy as np
from scorer.embedder import get_embedding, get_embeddings
from config import SCORING_WEIGHTS

SKILL_MATCH_THRESHOLD = 0.55


def cosine_similarity(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def calculate_semantic_score(jd_data, jd_text, resume_text):
    """Chunk-level semantic match (RAG path without a prebuilt index).

    Old behaviour embedded the whole JD and whole resume as single strings, but
    MiniLM truncates at 256 tokens, so only the first ~180 words of each were
    compared. Now every JD requirement is matched to its best resume chunk and
    the per-requirement scores are averaged (weighted by requirement type).
    """
    from rag.chunker import chunk_resume, embedding_text, build_jd_queries

    queries = build_jd_queries(jd_data, jd_text)
    chunks = chunk_resume(resume_text)
    if not queries or not chunks:
        return 0.0

    query_vecs = get_embeddings([q["text"] for q in queries])
    chunk_vecs = get_embeddings([embedding_text(c) for c in chunks])
    best = np.clip((query_vecs @ chunk_vecs.T).max(axis=1), 0.0, 1.0)
    weights = np.array([q["weight"] for q in queries], dtype="float32")
    return float(np.dot(best, weights) / weights.sum())


def candidate_skill_pool(candidate_data):
    """Listed skills plus technologies mentioned under projects (deduplicated)."""
    pool = list(candidate_data.get("skills", []) or [])
    for project in candidate_data.get("projects", []) or []:
        pool.extend(project.get("technologies", []) or [])
    seen, unique = set(), []
    for skill in pool:
        key = str(skill).strip().lower()
        if key and key not in seen:
            seen.add(key)
            unique.append(str(skill).strip())
    return unique


def calculate_skill_score(jd_skills, candidate_skills):
    if not jd_skills:
        return 1.0, []
    if not candidate_skills:
        return 0.0, []  

    jd_embeddings = get_embeddings(list(jd_skills))
    candidate_embeddings = get_embeddings(list(candidate_skills))

    matched_count = 0
    matched_skills = []

    for jd_skill, jd_emb in zip(jd_skills, jd_embeddings):
        best_match_score = 0.0
        best_match_skill = None

        for cand_skill, cand_emb in zip(candidate_skills, candidate_embeddings):
            sim = cosine_similarity(jd_emb, cand_emb)
            if sim > best_match_score:
                best_match_score = sim
                best_match_skill = cand_skill

        if best_match_score >= SKILL_MATCH_THRESHOLD:
            matched_count += 1
            matched_skills.append((jd_skill, best_match_skill, round(float(best_match_score), 2)))

    score = matched_count / len(jd_skills)
    return float(score), matched_skills


def calculate_experience_score(jd_min_years, jd_max_years, candidate_years):
    if jd_min_years == 0 and jd_max_years == 0:
        return 1.0  # no experience requirement stated

    if candidate_years >= jd_min_years:
        if jd_max_years > 0 and candidate_years > jd_max_years:
            # overqualified, still good but not perfect penalty for mismatch
            return 0.85
        return 1.0

    # underqualified - partial credit based on how close they are
    if jd_min_years == 0:
        return 1.0
    gap_ratio = candidate_years / jd_min_years
    return float(max(0.0, gap_ratio))


def calculate_education_score(jd_education_requirement, candidate_education_list):
    if not jd_education_requirement:
        return 1.0
    if not candidate_education_list:
        return 0.0

    jd_edu_embedding = get_embedding(jd_education_requirement)

    best_score = 0.0
    for edu in candidate_education_list:
        degree_text = edu.get("degree", "")
        if not degree_text:
            continue
        cand_emb = get_embedding(degree_text)
        sim = cosine_similarity(jd_edu_embedding, cand_emb)
        if sim > best_score:
            best_score = sim

    return float(max(0.0, min(1.0, best_score)))


def _normalise_weights(weights):
    merged = {**SCORING_WEIGHTS, **weights}
    total = sum(max(0.0, float(v)) for v in merged.values())
    if total <= 0:
        return dict(SCORING_WEIGHTS)
    return {k: max(0.0, float(v)) / total for k, v in merged.items()}


def calculate_final_score(jd_data, candidate_data, jd_full_text, resume_full_text, evidence=None, weights=None):
    """evidence: output of rag.retriever.gather_evidence. When given, its chunk-level
    semantic score is reused; otherwise it is computed on the fly from the resume text.
    weights: optional dict overriding config.SCORING_WEIGHTS (normalised to sum to 1)."""
    weights = _normalise_weights(weights or SCORING_WEIGHTS)
    if evidence is not None:
        semantic_score = float(evidence["semantic_score"])
    else:
        semantic_score = calculate_semantic_score(jd_data, jd_full_text, resume_full_text)

    skill_score, matched_skills = calculate_skill_score(
        jd_data.get("required_skills", []),
        candidate_skill_pool(candidate_data)
    )

    experience_score = calculate_experience_score(
        jd_data.get("min_experience_years", 0),
        jd_data.get("max_experience_years", 0),
        candidate_data.get("total_experience_years", 0)
    )

    education_score = calculate_education_score(
        jd_data.get("education_requirement", ""),
        candidate_data.get("education", [])
    )

    recency_score = 0.7  # placeholder, will be replaced with real recency logic later

    final_score = (
        semantic_score * weights["semantic"] +
        skill_score * weights["skills"] +
        experience_score * weights["experience"] +
        education_score * weights["education"] +
        recency_score * weights["recency"]
    )

    return {
        "final_score": round(float(final_score), 4),
        "semantic_score": round(semantic_score, 4),
        "skill_score": round(skill_score, 4),
        "experience_score": round(experience_score, 4),
        "education_score": round(education_score, 4),
        "recency_score": round(recency_score, 4),
        "matched_skills": matched_skills,
    }