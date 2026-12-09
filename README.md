<div align="center">

# 🎯 LayerMatch

### AI candidate ranking with Retrieval-Augmented Generation

**Ranks resumes against a job description by meaning, not keywords, and explains every decision with evidence quoted from the resume.**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![Groq](https://img.shields.io/badge/LLM-Llama%203.3%2070B%20(Groq)-F55036)
![FAISS](https://img.shields.io/badge/Vector%20Search-FAISS-0467DF)
![Sentence Transformers](https://img.shields.io/badge/Embeddings-MiniLM--L6--v2-FFD21E)
![License](https://img.shields.io/badge/License-MIT-green)

[Overview](#-overview) •
[Features](#-key-features) •
[Architecture](#-architecture) •
[How RAG Works](#-how-rag-works-in-layermatch) •
[Scoring](#-scoring-model) •
[Getting Started](#-getting-started) •
[Web UI](#-web-ui-streamlit) •
[Output](#-output) •
[Future Scope](#-future-scope)

</div>

---

## 📖 Overview

Recruiters read hundreds of resumes for every role. Keyword filters miss strong candidates who describe their skills differently, and generic AI scores give no reasons.

**LayerMatch** fixes both problems:

- It understands that *"built REST APIs on Spring Boot"* meets the requirement *"experience building large-scale web services"*, even though the words differ.
- It combines several signals (semantic fit, skills, experience, education) into one **transparent, weighted score**.
- It uses **RAG** to find the exact resume passages that support each job requirement. The LLM explains each ranking from that evidence instead of guessing.

---

## ✨ Key Features

| | Feature | Description |
|---|---|---|
| 🔍 | **Semantic matching** | Sentence embeddings match concepts, not exact keywords |
| 🧩 | **Section-aware chunking** | Resumes are split by Experience, Projects, Skills and other sections, so the whole resume is read, not just the first page |
| ⚡ | **Two-stage retrieval** | FAISS vector search shortlists the best candidates before any LLM call, so the pipeline scales to large pools |
| 🧠 | **LLM structured extraction** | Llama 3.3 70B turns unstructured JDs and resumes into clean JSON |
| 📊 | **Multi-signal scoring** | Weighted mix of semantic fit, skills, experience, education and recency |
| 📝 | **Grounded explanations** | Every explanation is based on retrieved resume passages, which reduces made-up claims |
| 💾 | **Incremental index cache** | Only new or edited resumes are re-embedded on later runs |
| 📁 | **PDF & DOCX support** | Parses common resume formats |
| 📤 | **JSON + CSV export** | Includes score breakdowns and per-requirement evidence |
| 🖥 | **Streamlit web UI** | Upload resumes, view ranked results and evidence, adjust weights live |

---

## 🏗 Architecture

### High-level pipeline

```mermaid
flowchart TD
    JD[📄 Job Description] --> JDX[🧠 LLM JD Extractor]
    JDX --> Q[🎯 Requirement Queries<br/>required · responsibilities · preferred]

    R[📂 Resumes PDF/DOCX] --> P[📑 Resume Parser]
    P --> C[🧩 Section-aware Chunker]
    C --> E[🔢 Embedder<br/>all-MiniLM-L6-v2]
    E --> VS[(🗄 FAISS Vector Index<br/>cached in index/)]

    Q --> S1{⚡ Stage 1<br/>Shortlist Top-K}
    VS --> S1

    S1 --> CX[🧠 LLM Candidate Extractor]
    S1 --> EV[🔍 Evidence Retrieval<br/>per requirement]
    VS --> EV

    CX --> SC[📊 Stage 2<br/>Multi-signal Scorer]
    EV --> SC
    SC --> RK[🏆 Ranker]

    RK --> EX[📝 Stage 3<br/>Grounded LLM Explainer]
    EV --> EX
    EX --> OUT[📤 JSON + CSV Output]
```

### Step by step

| Step | Module | What happens |
|---|---|---|
| 1 | `extractor/jd_extractor.py` | LLM extracts title, required and preferred skills, experience range, education and responsibilities from the JD |
| 2 | `parser/resume_parser.py` | Raw text is pulled from every PDF/DOCX |
| 3 | `rag/chunker.py` + `rag/vector_store.py` | Resumes are split into section chunks, embedded, and indexed in FAISS (cached) |
| 4 | `rag/retriever.py` | Each JD requirement queries the index; the top-K candidates are shortlisted |
| 5 | `extractor/candidate_extractor.py` + `scorer/` | Shortlisted resumes are parsed into JSON and scored on five signals |
| 6 | `ranker/ranker.py` | Candidates are sorted by final score |
| 7 | `explainer/explainer.py` | LLM writes a recruiter-style explanation from the retrieved evidence |
| 8 | `output_writer/writer.py` | Results are saved as JSON and CSV |

---

## 🧠 How RAG Works in LayerMatch

LayerMatch uses RAG to **rank and justify**, not as a chatbot.

```mermaid
flowchart LR
    subgraph Retrieve
        A[JD requirement<br/>'relational databases and SQL'] --> B[Vector search]
        B --> C["Best resume chunk<br/>'experience: optimized PostgreSQL<br/>queries with SQL indexing…'"]
    end
    subgraph Augment
        C --> D[Semantic score]
        C --> E[Evidence in prompt]
    end
    subgraph Generate
        E --> F[LLM explanation<br/>that cites real resume content]
    end
```

### Why RAG was needed

| Problem before RAG | Fix with RAG |
|---|---|
| The embedding model reads at most **256 tokens (~180 words)**. Embedding a whole resume only compared the header and summary, and skills and projects were never seen. | Resumes are split into ≤120-word chunks, so **every section** is embedded and compared |
| One averaged JD vector blurred all requirements together | **Each requirement** is matched to its best resume passage |
| Two LLM calls for **every** resume did not scale | Vector search **shortlists the top-K** first, so LLM cost depends on K, not on the pool size |
| Explanations saw only scores and job titles, so they could be generic or made up | Explanations are **grounded in retrieved passages** and follow strict grounding rules |

### Measured impact

On a controlled test with a backend engineer and a graphic designer applying for an SDE role:

| Method | Backend Engineer | Graphic Designer | Correct order? |
|---|---|---|---|
| Whole-document embedding (before) | 0.14 | 0.30 | ❌ |
| **Chunk-level RAG (now)** | **0.44** | 0.19 | ✅ |

---

## 📊 Scoring Model

```
Final Score = 0.40 × Semantic + 0.25 × Skills + 0.20 × Experience + 0.10 × Education + 0.05 × Recency
```

| Signal | Weight | How it is computed |
|---|---|---|
| **Semantic** | 40% | Weighted average over JD requirements of the best-matching resume chunk (required 1.0 · responsibilities 0.7 · preferred 0.5) |
| **Skills** | 25% | Share of required skills matched by embedding similarity (≥ 0.55) against listed skills **and** project technologies |
| **Experience** | 20% | Full credit inside the JD's range, 0.85 if over-qualified, partial credit in proportion to the gap if under-qualified |
| **Education** | 10% | Embedding similarity between the candidate's degree and the JD requirement |
| **Recency** | 5% | Placeholder (0.7) for now, see [Future Scope](#-future-scope) |

All weights can be changed in `config.py`.

---

## 🛠 Tech Stack

| Layer | Technology |
|---|---|
| Language | Python 3.10+ |
| LLM | Groq API, Llama 3.3 70B Versatile |
| Embeddings | `sentence-transformers` · `all-MiniLM-L6-v2` (384-dim, runs locally) |
| Vector search | FAISS (`IndexFlatIP` on normalized vectors), with a NumPy fallback |
| Parsing | `pdfplumber`, `python-docx` |
| Numerics | NumPy |

---

## 📂 Project Structure

```
LayerMatch/
├── app.py                      # Streamlit web UI
├── main.py                     # Command-line entry point
├── pipeline.py                 # Shared RAG ranking pipeline (used by CLI + UI)
├── config.py                   # Model, weights, paths, RAG settings
├── requirements.txt
│
├── parser/
│   └── resume_parser.py        # PDF / DOCX → text
├── extractor/
│   ├── jd_extractor.py         # JD → structured JSON (LLM)
│   └── candidate_extractor.py  # Resume → structured JSON (LLM)
├── rag/
│   ├── chunker.py              # Section detection, chunking, JD → queries
│   ├── vector_store.py         # FAISS index + incremental disk cache
│   └── retriever.py            # Shortlisting + per-requirement evidence
├── scorer/
│   ├── embedder.py             # Sentence embeddings (single + batched)
│   └── scorer.py               # Multi-signal weighted scoring
├── ranker/
│   └── ranker.py               # Sort + assign ranks
├── explainer/
│   └── explainer.py            # Grounded recruiter explanations (LLM)
├── output_writer/
│   └── writer.py               # JSON + CSV export
│
├── data/
│   ├── job_description.txt     # Your JD goes here
│   └── resumes/                # Your PDF/DOCX resumes go here
├── index/                      # Auto-generated vector cache (git-ignored)
└── output/                     # Ranked results (git-ignored)
```

---

## 🚀 Getting Started

### 1. Clone and install

```bash
git clone https://github.com/suchismitab0511/LayerMatch.git
cd LayerMatch
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

### 2. Add your API key

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_key_here
```

Get a free key at [console.groq.com](https://console.groq.com).

### 3. Add your inputs

- Paste the job description into `data/job_description.txt`
- Put resumes (`.pdf` / `.docx`) into `data/resumes/`

### 4. Run

**Web UI (recommended)**

```bash
streamlit run app.py
```

**Command line**

```bash
python main.py
```

```
============================================================
   LAYERMATCH — AI Candidate Ranking Engine (RAG)
============================================================
Parsing resumes...
[1/6] Extracting job description structure...
[2/6] Indexing 12 resume(s)...
[3/6] Retrieving top 50 candidates...
[4/6] Extracting + scoring ...
[5/6] Ranking candidates...
[6/6] Explaining ...
Saving results...
```

---

## 🖥 Web UI (Streamlit)

```bash
streamlit run app.py
```

Opens at `http://localhost:8501`.

| Area | What you can do |
|---|---|
| **Inputs** | Paste or edit the JD; upload PDF/DOCX resumes, or include the ones in `data/resumes/` |
| **Sidebar** | Enter a Groq key if `.env` doesn't have one; set the shortlist size (top-K); turn LLM explanations on or off; tune scoring weights |
| **📊 Ranking** | Bar chart of final scores with hover tooltips, plus a table with per-signal progress bars |
| **🔍 Candidate details** | Score breakdown, recruiter summary, ✅/❌ required-skill checklist, and **retrieved resume evidence** for each requirement (strong / partial / weak) |
| **📄 Parsed JD** | The structured requirements the LLM extracted |
| **⬇️ Export** | Download the results as JSON or CSV |

> 💡 Changing the weight sliders **re-ranks instantly without new API calls**, because component scores are stored after each run.

---

## ⚙️ Configuration

All settings are in `config.py`:

| Setting | Default | Purpose |
|---|---|---|
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformer model |
| `SCORING_WEIGHTS` | 40/25/20/10/5 | Weight of each scoring signal |
| `CHUNK_SIZE_WORDS` | 120 | Words per resume chunk (kept under the model's token limit) |
| `CHUNK_OVERLAP_WORDS` | 30 | Overlap between chunks |
| `RAG_TOP_K` | 50 | Candidates passed to the LLM stages |
| `RAG_SEARCH_DEPTH` | 500 | Chunks retrieved per requirement during shortlisting |
| `EVIDENCE_PER_REQUIREMENT` | 2 | Resume passages kept per requirement |
| `INDEX_DIR` | `index/` | Vector cache location |

> 💡 Changing the embedding model or chunk settings rebuilds the index automatically.

---

## 📤 Output

Results are saved to `output/` with a timestamp.

**JSON** (full detail):

```json
{
  "job_title": "Software Development Engineer",
  "total_candidates": 12,
  "retrieval": { "pool_size": 12, "shortlisted": 12, "chunks_indexed": 96, "jd_queries": 14 },
  "ranked_candidates": [
    {
      "rank": 1,
      "name": "Jane Doe",
      "final_score": 0.7421,
      "retrieval_score": 0.4386,
      "score_breakdown": { "semantic": 0.44, "skills": 0.8, "experience": 1.0, "education": 0.71 },
      "matched_skills": [["Java", "Java", 1.0]],
      "evidence": [
        {
          "requirement": "Knowledge of relational databases and SQL",
          "best_similarity": 0.61,
          "top_passage": { "section": "experience", "text": "Optimized PostgreSQL queries..." }
        }
      ],
      "explanation": "Jane ranks #1 because..."
    }
  ]
}
```

**CSV**: one row per candidate with rank, scores and explanation, ready for Excel or Google Sheets.

---

## ⚠️ Known Limitations

- Recency scoring is still a fixed placeholder
- No OCR yet for scanned or image-only PDFs
- The skill-match threshold (0.55) has not been fully tuned
- Section detection relies on common English resume headings
- The LLM stages depend on Groq API availability and rate limits

---

## 🔮 Future Scope

### Near term
- [ ] **Real recency scoring**: weight skills by how recently they were used, from work-history dates
- [ ] **OCR support**: handle scanned PDFs with Tesseract or a vision model
- [ ] **Cross-encoder re-ranking**: re-score the shortlist with a cross-encoder for more precise evidence
- [ ] **Skill normalization**: split compound JD requirements and map synonyms (e.g. *Postgres ↔ PostgreSQL*)
- [ ] **Pytest suite**: offline unit tests with mocked LLM calls

### Mid term
- [x] **Web UI**: Streamlit app with uploads, evidence view and live re-weighting
- [ ] **Hosted demo**: deploy the Streamlit app (Streamlit Community Cloud / Hugging Face Spaces)
- [ ] **REST API**: FastAPI service for ATS integrations
- [ ] **Scalable indexing**: FAISS HNSW/IVF indexes for pools of 100k+ candidates
- [ ] **Hybrid search**: combine BM25 keyword search with dense vectors
- [ ] **Bias and fairness checks**: hide names and other personal details before scoring, plus audit reports

### Long term
- [ ] **Recruiter Q&A over candidates**: ask *"who has led a migration to Kubernetes?"* across the whole pool
- [ ] **Feedback loop**: learn scoring weights from recruiter shortlisting decisions
- [ ] **Multi-JD matching**: match each candidate against many open roles at once
- [ ] **Multilingual resumes**: multilingual embedding models
- [ ] **Interview question generation**: targeted questions for each candidate's gaps

---

## 🤝 Contributing

Contributions are welcome:

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m "Add your feature"`
4. Push and open a Pull Request

---

## 📜 License

Released under the [MIT License](LICENSE).

<div align="center">

**Built with ❤️ by Suchismita Biswal**

⭐ Star this repo if you find it useful!

</div>
