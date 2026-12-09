import os
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

SCORING_WEIGHTS = {
    "semantic":   0.40,
    "skills":     0.25,
    "experience": 0.20,
    "education":  0.10,
    "recency":    0.05,
}

RESUME_DIR   = "data/resumes/"
JD_FILE      = "data/job_description.txt"
OUTPUT_FILE  = "output/ranked_candidates.json"

# ---- RAG settings ----
INDEX_DIR             = "index/"   # persisted chunk embeddings (git-ignored)
CHUNK_SIZE_WORDS      = 120        # MiniLM truncates at 256 tokens (~180 words); stay under it
CHUNK_OVERLAP_WORDS   = 30
RAG_TOP_K             = 50         # candidates passed from retrieval to LLM extraction/scoring
RAG_SEARCH_DEPTH      = 500        # chunks fetched per JD requirement during shortlisting
EVIDENCE_PER_REQUIREMENT = 2       # resume passages kept per JD requirement for explanations
