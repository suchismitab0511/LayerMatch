"""Persistent chunk-level vector store for resumes.

Layout on disk (INDEX_DIR, git-ignored):
    embeddings.npy   float32 [n_chunks, dim], L2-normalised
    chunks.json      [{"candidate_id", "section", "text"}] aligned with embeddings
    manifest.json    {"model", "chunk_size", "chunk_overlap", "files": {candidate_id: sha1}}

Rebuilds are incremental: a resume whose text hash is unchanged reuses its
cached embeddings, so only new/edited resumes are re-embedded.
"""
import hashlib
import json
import os

import numpy as np

from config import EMBEDDING_MODEL, CHUNK_SIZE_WORDS, CHUNK_OVERLAP_WORDS, INDEX_DIR
from rag.chunker import chunk_resume, embedding_text
from scorer.embedder import get_embeddings

try:
    import faiss
except ImportError:  # numpy fallback keeps the pipeline usable without faiss
    faiss = None


def _sha1(text):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


class ResumeVectorStore:
    def __init__(self, embeddings, chunks):
        self.embeddings = embeddings.astype("float32")
        self.chunks = chunks
        self._by_candidate = {}
        for i, chunk in enumerate(chunks):
            self._by_candidate.setdefault(chunk["candidate_id"], []).append(i)

        self.index = None
        if faiss is not None and len(chunks):
            self.index = faiss.IndexFlatIP(self.embeddings.shape[1])
            self.index.add(self.embeddings)

    # ---------- construction ----------

    @classmethod
    def build_or_load(cls, resumes, index_dir=INDEX_DIR):
        """resumes: {candidate_id: resume_text}. Returns a store covering exactly these resumes."""
        cached_emb, cached_chunks, manifest = cls._load_cache(index_dir)
        cache_valid = (
            manifest.get("model") == EMBEDDING_MODEL
            and manifest.get("chunk_size") == CHUNK_SIZE_WORDS
            and manifest.get("chunk_overlap") == CHUNK_OVERLAP_WORDS
        )
        cached_hashes = manifest.get("files", {}) if cache_valid else {}

        cached_rows = {}
        if cache_valid:
            for i, chunk in enumerate(cached_chunks):
                cached_rows.setdefault(chunk["candidate_id"], []).append(i)

        all_emb, all_chunks, new_hashes = [], [], {}
        to_embed_chunks = []
        reused = 0

        for cid, text in resumes.items():
            digest = _sha1(text)
            new_hashes[cid] = digest
            if cached_hashes.get(cid) == digest and cid in cached_rows:
                rows = cached_rows[cid]
                all_emb.append(cached_emb[rows])
                all_chunks.extend(cached_chunks[r] for r in rows)
                reused += 1
            else:
                for chunk in chunk_resume(text):
                    to_embed_chunks.append({"candidate_id": cid, **chunk})

        if to_embed_chunks:
            vectors = get_embeddings([embedding_text(c) for c in to_embed_chunks])
            all_emb.append(vectors)
            all_chunks.extend(to_embed_chunks)

        embeddings = (
            np.vstack(all_emb) if all_emb
            else get_embeddings([])
        )
        print(f"  Index: {len(resumes)} resumes, {len(all_chunks)} chunks "
              f"({reused} cached, {len(resumes) - reused} embedded)"
              f"{'' if faiss else ' [faiss not installed, using numpy search]'}")

        store = cls(embeddings, all_chunks)
        store._save(index_dir, new_hashes)
        return store

    @staticmethod
    def _load_cache(index_dir):
        try:
            emb = np.load(os.path.join(index_dir, "embeddings.npy"))
            with open(os.path.join(index_dir, "chunks.json"), encoding="utf-8") as f:
                chunks = json.load(f)
            with open(os.path.join(index_dir, "manifest.json"), encoding="utf-8") as f:
                manifest = json.load(f)
            if len(chunks) != len(emb):
                return None, [], {}
            return emb, chunks, manifest
        except (FileNotFoundError, ValueError, json.JSONDecodeError):
            return None, [], {}

    def _save(self, index_dir, file_hashes):
        os.makedirs(index_dir, exist_ok=True)
        np.save(os.path.join(index_dir, "embeddings.npy"), self.embeddings)
        with open(os.path.join(index_dir, "chunks.json"), "w", encoding="utf-8") as f:
            json.dump(self.chunks, f)
        with open(os.path.join(index_dir, "manifest.json"), "w", encoding="utf-8") as f:
            json.dump({
                "model": EMBEDDING_MODEL,
                "chunk_size": CHUNK_SIZE_WORDS,
                "chunk_overlap": CHUNK_OVERLAP_WORDS,
                "files": file_hashes,
            }, f, indent=2)

    # ---------- queries ----------

    def __len__(self):
        return len(self.chunks)

    def candidate_ids(self):
        return list(self._by_candidate)

    def search(self, query_vectors, k):
        """Top-k chunks per query across the whole pool. Returns (scores, chunk_indices)."""
        k = min(k, len(self.chunks))
        if k == 0:
            return np.zeros((len(query_vectors), 0)), np.zeros((len(query_vectors), 0), dtype=int)
        if self.index is not None:
            return self.index.search(query_vectors.astype("float32"), k)
        sims = query_vectors @ self.embeddings.T
        idx = np.argsort(-sims, axis=1)[:, :k]
        return np.take_along_axis(sims, idx, axis=1), idx

    def candidate_similarities(self, candidate_id, query_vectors):
        """Exact [n_queries, n_candidate_chunks] similarity matrix plus the chunk rows."""
        rows = self._by_candidate.get(candidate_id, [])
        if not rows:
            return np.zeros((len(query_vectors), 0)), []
        return query_vectors @ self.embeddings[rows].T, rows
