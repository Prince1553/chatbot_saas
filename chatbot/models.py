from django.db import models


class Document(models.Model):
    """One row per ingested source: a PDF, a DOCX, or a scraped URL/domain."""

    SOURCE_CHOICES = [
        ("pdf", "PDF"),
        ("docx", "DOCX"),
        ("url", "URL"),
    ]

    document_id = models.CharField(max_length=64, unique=True, db_index=True)
    name = models.CharField(max_length=512)
    source_type = models.CharField(max_length=10, choices=SOURCE_CHOICES)
    content_hash = models.CharField(max_length=64, null=True, blank=True, db_index=True)
    chunk_count = models.IntegerField(default=0)
    faqs_ready = models.BooleanField(default=False)   # true once the 20 warm-up Q&As are cached
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return f"{self.document_id} ({self.source_type})"


class Chunk(models.Model):
    """Backing store for VECTOR_BACKEND=sqlite — a pure-Python, zero-native-
    dependency vector store. Every chunk + its Gemini embedding is a row here;
    search does a brute-force cosine similarity scan in Python/numpy. No
    C-extension or Rust binding is involved anywhere, so it cannot suffer the
    native-crash issues some Windows setups hit with chromadb's Rust core.

    Fine for MVP/small-to-medium scale (a few hundred documents, a few
    thousand chunks each) — swap to Elasticsearch/Pinecone/ChromaDB later if
    you outgrow a brute-force scan.
    """
    document_id = models.CharField(max_length=64, db_index=True)
    content = models.TextField()
    embedding = models.JSONField()
    content_hash = models.CharField(max_length=64, null=True, blank=True, db_index=True)
    source_type = models.CharField(max_length=10, null=True, blank=True)


class ChatLog(models.Model):
    """Optional durable audit trail. The hot path (cache hit/miss) lives in Redis;
    this table is just for analytics / debugging and is written to after the fact."""

    document = models.ForeignKey(Document, on_delete=models.CASCADE, related_name="logs")
    session_id = models.CharField(max_length=128, db_index=True)
    question = models.TextField()
    answer = models.TextField()
    route = models.CharField(max_length=32)   # exact_cache_hit | semantic_cache_hit | llm | clarification
    created_at = models.DateTimeField(auto_now_add=True)
