"""Split resumes into section-aware chunks and turn a JD into requirement queries.

all-MiniLM-L6-v2 truncates input at 256 tokens (~180 words), so embedding a whole
resume only "sees" its header. Chunks are kept below that limit so every part of
the resume is actually embedded.
"""
import re
from config import CHUNK_SIZE_WORDS, CHUNK_OVERLAP_WORDS

SECTION_HEADINGS = {
    "summary": "summary", "profile": "summary", "objective": "summary",
    "about me": "summary", "professional summary": "summary",
    "experience": "experience", "work experience": "experience",
    "professional experience": "experience", "employment": "experience",
    "employment history": "experience", "work history": "experience",
    "internships": "experience", "internship": "experience",
    "projects": "projects", "personal projects": "projects",
    "academic projects": "projects", "key projects": "projects",
    "skills": "skills", "technical skills": "skills", "core skills": "skills",
    "technologies": "skills", "tech stack": "skills", "core competencies": "skills",
    "education": "education", "academic background": "education",
    "certifications": "certifications", "certificates": "certifications",
    "achievements": "achievements", "awards": "achievements",
    "publications": "publications", "research": "publications",
}

# Requirement-type weights used when aggregating per-requirement similarity.
QUERY_WEIGHTS = {"required": 1.0, "responsibility": 0.7, "preferred": 0.5}


def _detect_heading(line):
    cleaned = re.sub(r"[^a-z ]", "", line.lower()).strip()
    if not cleaned or len(cleaned.split()) > 4:
        return None
    return SECTION_HEADINGS.get(cleaned)


def split_sections(text):
    """Return [(section_name, section_text)] in document order."""
    sections = []
    current_name, current_lines = "header", []

    for line in text.splitlines():
        heading = _detect_heading(line)
        if heading:
            if any(l.strip() for l in current_lines):
                sections.append((current_name, "\n".join(current_lines).strip()))
            current_name, current_lines = heading, []
        else:
            current_lines.append(line)

    if any(l.strip() for l in current_lines):
        sections.append((current_name, "\n".join(current_lines).strip()))
    return sections


def _window(words, size, overlap):
    if len(words) <= size:
        return [words]
    step = max(1, size - overlap)
    windows = []
    for start in range(0, len(words), step):
        windows.append(words[start:start + size])
        if start + size >= len(words):
            break
    return windows


def chunk_resume(text, size=CHUNK_SIZE_WORDS, overlap=CHUNK_OVERLAP_WORDS):
    """Return list of {"section", "text"} chunks, each under the embedder's token limit."""
    chunks = []
    for section, body in split_sections(text):
        words = body.split()
        if not words:
            continue
        for window in _window(words, size, overlap):
            chunks.append({"section": section, "text": " ".join(window)})
    return chunks


def embedding_text(chunk):
    """Text actually sent to the embedder: section name gives the model context."""
    return f"{chunk['section']}: {chunk['text']}"


def build_jd_queries(jd_data, jd_text):
    """Turn the structured JD into individual retrieval queries.

    Each requirement becomes its own query so it is matched against the most
    relevant resume chunk instead of being averaged into one JD vector.
    """
    queries = []
    jd_data = jd_data or {}
    for skill in jd_data.get("required_skills", []) or []:
        queries.append({"text": skill, "type": "required"})
    for resp in jd_data.get("responsibilities", []) or []:
        queries.append({"text": resp, "type": "responsibility"})
    for skill in jd_data.get("preferred_skills", []) or []:
        queries.append({"text": skill, "type": "preferred"})

    if not queries:
        # Fallback: use bullet / non-trivial lines from the raw JD.
        for line in jd_text.splitlines():
            line = line.strip(" -•*\t")
            if len(line.split()) >= 4:
                queries.append({"text": line, "type": "required"})

    for q in queries:
        q["weight"] = QUERY_WEIGHTS[q["type"]]
    return queries
