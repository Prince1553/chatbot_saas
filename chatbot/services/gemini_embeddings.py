"""
Gemini embeddings ("small" output dimension) — drop-in replacement for the old
local sentence-transformers model.

Uses gemini-embedding-001, which lets you request a smaller output_dimensionality
(768 is a good, cheap "small" size — full size is 3072). Smaller vectors = smaller
Elasticsearch/Pinecone index and faster cosine-similarity math for the Redis cache.
"""

import time
from django.conf import settings
from google import genai
from google.genai import types

_client = None


def _get_client():
    global _client
    if _client is None:
        _client = genai.Client(api_key=settings.GEMINI_API_KEY)
    return _client


def _embed(texts, task_type):
    """texts: str or list[str] -> list[list[float]] (or single list[float] if input was a str)"""
    single = isinstance(texts, str)
    if single:
        texts = [texts]

    client = _get_client()
    config = types.EmbedContentConfig(
        task_type=task_type,
        output_dimensionality=settings.GEMINI_EMBED_DIM,
    )

    # Gemini batches ~100 inputs per call comfortably; chunk defensively for large docs.
    out = []
    batch_size = 90
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        for attempt in range(3):
            try:
                resp = client.models.embed_content(
                    model=settings.GEMINI_EMBED_MODEL,
                    contents=batch,
                    config=config,
                )
                out.extend([e.values for e in resp.embeddings])
                break
            except Exception as e:
                if attempt == 2:
                    raise
                time.sleep(2 ** attempt)

    return out[0] if single else out


def embed_documents(chunks):
    """Embeddings used when INDEXING chunks into the vector store."""
    return _embed(chunks, task_type="RETRIEVAL_DOCUMENT")


def embed_query(question):
    """Embedding used for a live user QUESTION (retrieval + semantic cache lookup)."""
    return _embed(question, task_type="RETRIEVAL_QUERY")


class GeminiEmbeddingModel:
    """Thin adapter so the rest of the codebase can keep calling
    `embed_model.encode(...)` like it did with SentenceTransformer."""

    def encode(self, texts, **kwargs):
        if isinstance(texts, str):
            return embed_query(texts)
        return embed_documents(list(texts))


def get_embedding_model():
    return GeminiEmbeddingModel()
