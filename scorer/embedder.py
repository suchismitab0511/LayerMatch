import numpy as np
from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL

model = SentenceTransformer(EMBEDDING_MODEL)


def get_embedding(text):
    if not text or not text.strip():
        return None
    return model.encode(text)


def get_embeddings(texts, batch_size=64):
    """Batch-encode texts into L2-normalised float32 vectors (dot product == cosine)."""
    if not texts:
        return np.zeros((0, model.get_sentence_embedding_dimension()), dtype="float32")
    vectors = model.encode(
        texts,
        batch_size=batch_size,
        normalize_embeddings=True,
        show_progress_bar=len(texts) > 500,
    )
    return np.asarray(vectors, dtype="float32")
