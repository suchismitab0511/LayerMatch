"""Two retrieval operations on top of the vector store.

1. shortlist_candidates  - stage-1 recall: cheap vector search over the whole pool
                           picks the top-K candidates that go on to LLM extraction.
2. gather_evidence       - per candidate, the best-matching resume passages for each
                           JD requirement. Feeds the semantic score and grounds the
                           LLM explanation.
"""
import numpy as np

from config import RAG_TOP_K, RAG_SEARCH_DEPTH, EVIDENCE_PER_REQUIREMENT
from scorer.embedder import get_embeddings


def embed_queries(queries):
    return get_embeddings([q["text"] for q in queries])


def _weighted_coverage(best_per_query, weights):
    best = np.clip(best_per_query, 0.0, 1.0)
    return float(np.dot(best, weights) / weights.sum()) if weights.sum() else 0.0


def shortlist_candidates(store, queries, query_vectors, top_k=RAG_TOP_K):
    """Return [(candidate_id, retrieval_score)] best first, at most top_k long.

    retrieval_score = weighted mean over JD requirements of the candidate's best
    chunk similarity to that requirement (0 if no chunk made the per-query top list).
    """
    candidate_ids = store.candidate_ids()
    if not queries or not candidate_ids:
        return [(cid, 0.0) for cid in candidate_ids][:top_k]

    weights = np.array([q["weight"] for q in queries], dtype="float32")
    depth = max(RAG_SEARCH_DEPTH, top_k * 20)
    scores, indices = store.search(query_vectors, depth)

    best = {}  # candidate_id -> per-query best similarity
    for qi in range(len(queries)):
        for score, idx in zip(scores[qi], indices[qi]):
            if idx < 0:
                continue
            cid = store.chunks[idx]["candidate_id"]
            vec = best.setdefault(cid, np.zeros(len(queries), dtype="float32"))
            if score > vec[qi]:
                vec[qi] = score

    ranked = sorted(
        ((cid, _weighted_coverage(vec, weights)) for cid, vec in best.items()),
        key=lambda x: x[1], reverse=True,
    )
    return ranked[:top_k]


def gather_evidence(store, candidate_id, queries, query_vectors, per_requirement=EVIDENCE_PER_REQUIREMENT):
    """Exact per-requirement retrieval within one candidate's resume.

    Returns {"semantic_score": float, "requirements": [{requirement, type, best_similarity,
    passages: [{section, text, similarity}]}]}.
    """
    sims, rows = store.candidate_similarities(candidate_id, query_vectors)
    if not rows or not queries:
        return {"semantic_score": 0.0, "requirements": []}

    weights = np.array([q["weight"] for q in queries], dtype="float32")
    best_per_query = sims.max(axis=1)

    requirements = []
    for qi, query in enumerate(queries):
        order = np.argsort(-sims[qi])[:per_requirement]
        requirements.append({
            "requirement": query["text"],
            "type": query["type"],
            "best_similarity": round(float(best_per_query[qi]), 4),
            "passages": [
                {
                    "section": store.chunks[rows[j]]["section"],
                    "text": store.chunks[rows[j]]["text"],
                    "similarity": round(float(sims[qi, j]), 4),
                }
                for j in order
            ],
        })

    return {
        "semantic_score": _weighted_coverage(best_per_query, weights),
        "requirements": requirements,
    }
