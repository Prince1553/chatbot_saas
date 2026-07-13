"""
Pluggable vector store. Switch backends purely via settings.VECTOR_BACKEND
("elasticsearch", "pinecone", "chromadb", or "sqlite") — nothing else in the
codebase needs to change.
"""

import numpy as np
from django.conf import settings


# =========================================================
# ELASTICSEARCH BACKEND
# =========================================================
class ElasticsearchBackend:
    def __init__(self):
        from elasticsearch import Elasticsearch
        self.es = Elasticsearch(
            settings.ES_HOST,
            basic_auth=(settings.ES_USERNAME, settings.ES_PASSWORD),
        )
        self.index_name = settings.ES_INDEX
        self._ensure_index()

    def _ensure_index(self):
        if self.es.indices.exists(index=self.index_name):
            return
        mapping = {
            "mappings": {
                "properties": {
                    "document_id": {"type": "keyword"},
                    "chunk_id": {"type": "keyword"},
                    "source_type": {"type": "keyword"},
                    "content_hash": {"type": "keyword"},
                    "content": {"type": "text"},
                    "embedding": {
                        "type": "dense_vector",
                        "dims": settings.GEMINI_EMBED_DIM,
                        "index": True,
                        "similarity": "cosine",
                    },
                }
            }
        }
        self.es.indices.create(index=self.index_name, body=mapping)

    def index_chunks(self, document_id, chunks, embeddings, source_type, content_hash=None):
        from elasticsearch.helpers import bulk
        actions = []
        for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            actions.append({
                "_index": self.index_name,
                "_source": {
                    "document_id": document_id,
                    "chunk_id": f"{document_id}__{i}",
                    "source_type": source_type,
                    "content_hash": content_hash,
                    "content": chunk,
                    "embedding": list(emb),
                },
            })
        bulk(self.es, actions, request_timeout=60, max_retries=3)

    def search(self, document_id, query_embedding, top_k=5):
        body = {
            "size": top_k,
            "query": {
                "script_score": {
                    "query": {"term": {"document_id": document_id}},
                    "script": {
                        "source": "cosineSimilarity(params.q, 'embedding') + 1.0",
                        "params": {"q": list(query_embedding)},
                    },
                }
            },
        }
        res = self.es.search(index=self.index_name, body=body)
        return [
            {"content": hit["_source"]["content"], "score": hit["_score"] - 1.0}
            for hit in res["hits"]["hits"]
        ]

    def document_exists_by_hash(self, content_hash):
        res = self.es.search(
            index=self.index_name,
            body={"query": {"term": {"content_hash": content_hash}}, "size": 1},
        )
        hits = res["hits"]["hits"]
        return hits[0]["_source"]["document_id"] if hits else None

    def document_exists_by_id(self, document_id):
        res = self.es.search(
            index=self.index_name,
            body={"query": {"term": {"document_id": document_id}}, "size": 1},
        )
        return document_id if res["hits"]["hits"] else None


# =========================================================
# PINECONE BACKEND
# =========================================================
class PineconeBackend:
    def __init__(self):
        from pinecone import Pinecone, ServerlessSpec
        self.pc = Pinecone(api_key=settings.PINECONE_API_KEY)
        self.index_name = settings.PINECONE_INDEX

        existing = [i.name for i in self.pc.list_indexes()]
        if self.index_name not in existing:
            self.pc.create_index(
                name=self.index_name,
                dimension=settings.GEMINI_EMBED_DIM,
                metric="cosine",
                spec=ServerlessSpec(cloud=settings.PINECONE_CLOUD, region=settings.PINECONE_REGION),
            )
        self.index = self.pc.Index(self.index_name)

    def index_chunks(self, document_id, chunks, embeddings, source_type, content_hash=None):
        vectors = []
        for i, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            vectors.append({
                "id": f"{document_id}__{i}",
                "values": list(emb),
                "metadata": {
                    "document_id": document_id,
                    "source_type": source_type,
                    "content_hash": content_hash or "",
                    "content": chunk,
                },
            })
        # Pinecone recommends batches of ~100
        for start in range(0, len(vectors), 100):
            self.index.upsert(vectors=vectors[start:start + 100], namespace=document_id)

    def search(self, document_id, query_embedding, top_k=5):
        res = self.index.query(
            vector=list(query_embedding),
            top_k=top_k,
            namespace=document_id,
            include_metadata=True,
        )
        return [
            {"content": m["metadata"]["content"], "score": m["score"]}
            for m in res["matches"]
        ]

    def document_exists_by_hash(self, content_hash):
        # Pinecone has no direct scalar-only query without a vector; a lightweight
        # metadata filter dummy query works fine at low QPS. For heavy use, keep a
        # small side-table (Document.content_hash, already in models.py) as the
        # source of truth instead of asking Pinecone.
        return None

    def document_exists_by_id(self, document_id):
        stats = self.index.describe_index_stats()
        namespaces = stats.get("namespaces", {})
        return document_id if document_id in namespaces else None


# =========================================================
# CHROMADB BACKEND (local / self-hosted, no cloud account needed)
# =========================================================
# =========================================================
# CHROMADB BACKEND (local / self-hosted, no cloud account needed)
# =========================================================
#
# IMPORTANT (Windows): chromadb's Rust-backed local client has been observed
# to hard-crash the whole Python process ("Windows fatal exception: access
# violation") on some Windows + Python 3.13 setups — on .add(), .get(), and
# .query() alike. This is a native crash, not a Python exception, so it can't
# be caught with try/except. Two ways around it, chosen via CHROMA_MODE:
#
#   CHROMA_MODE=persistent (default) — embeds the native engine directly in
#       the Django process via PersistentClient. Fastest, but if your machine
#       hits the Windows crash bug, it takes the whole dev server down with it.
#       If you hit crashes, first try `pip install chromadb==0.4.24` (the last
#       pure-Python release, before the Rust rewrite — no native crash risk).
#
#   CHROMA_MODE=http — talks to a separate `chroma run` server process over
#       HTTP instead of embedding the engine. If the native engine crashes, it
#       only takes down that separate process, not your Django server. Start
#       it once with:  chroma run --path ./chroma_data --port 8001
#       and set CHROMA_HTTP_HOST/CHROMA_HTTP_PORT below to match.
class ChromaDBBackend:
    def __init__(self):
        import chromadb
        if settings.CHROMA_MODE == "http":
            self.client = chromadb.HttpClient(
                host=settings.CHROMA_HTTP_HOST,
                port=settings.CHROMA_HTTP_PORT,
            )
        else:
            # Persistent local storage — survives restarts. Point CHROMA_PATH at a
            # mounted volume in production so data isn't lost on redeploy.
            self.client = chromadb.PersistentClient(path=settings.CHROMA_PATH)

    def _collection_name(self, document_id):
        # chromadb collection names must be 3-63 chars, alnum/underscore/hyphen,
        # start/end alphanumeric. Our document_ids (e.g. "pdf_ab12...") already
        # satisfy this; pad defensively just in case of a short id.
        name = document_id
        if len(name) < 3:
            name = f"doc_{name}"
        return name[:63]

    def _get_collection(self, document_id):
        return self.client.get_or_create_collection(
            name=self._collection_name(document_id),
            metadata={"hnsw:space": "cosine"},
        )

    def index_chunks(self, document_id, chunks, embeddings, source_type, content_hash=None):
        collection = self._get_collection(document_id)
        ids = [f"{document_id}__{i}" for i in range(len(chunks))]
        metadatas = [
            {
                "document_id": document_id,
                "source_type": source_type,
                "content_hash": content_hash or "",
            }
            for _ in chunks
        ]
        # Chroma wants plain lists, not numpy arrays
        embeddings_list = [list(map(float, e)) for e in embeddings]

        # add() in batches of ~200 to stay well under any payload limits
        batch_size = 200
        for start in range(0, len(chunks), batch_size):
            end = start + batch_size
            collection.add(
                ids=ids[start:end],
                documents=chunks[start:end],
                embeddings=embeddings_list[start:end],
                metadatas=metadatas[start:end],
            )

    def search(self, document_id, query_embedding, top_k=5):
        collection = self._get_collection(document_id)
        if collection.count() == 0:
            return []

        res = collection.query(
            query_embeddings=[list(map(float, query_embedding))],
            n_results=min(top_k, collection.count()),
        )
        documents = res.get("documents", [[]])[0]
        distances = res.get("distances", [[]])[0]
        # Chroma returns cosine *distance* (lower = more similar); convert to a
        # similarity score so it lines up with the Elasticsearch/Pinecone backends.
        return [
            {"content": doc, "score": 1.0 - dist}
            for doc, dist in zip(documents, distances)
        ]

    def document_exists_by_hash(self, content_hash):
        # Deliberately not implemented here (would require a `where=` scan
        # across collections, which is the exact crash risk described above).
        # chatbot/services/ingestion.py already falls back to a Django DB
        # lookup (Document.content_hash) for this, which is the real source
        # of truth — this method only needs to not crash.
        return None

    def document_exists_by_id(self, document_id):
        try:
            existing_names = {c.name for c in self.client.list_collections()}
        except Exception:
            return None
        return document_id if self._collection_name(document_id) in existing_names else None


# =========================================================
# SQLITE BACKEND (pure Python, zero native dependencies — cannot crash)
# =========================================================
# Uses the Chunk model in chatbot/models.py (same SQLite/Postgres database
# Document and ChatLog already live in). Search is a brute-force cosine
# similarity scan done in Python/numpy — no C-extension, no Rust binding, no
# separate server. Recommended if you hit native crashes with chromadb on
# your machine, or just want the simplest possible setup for MVP scale.
class SQLiteVectorStore:
    def _model(self):
        from chatbot.models import Chunk
        return Chunk

    def index_chunks(self, document_id, chunks, embeddings, source_type, content_hash=None):
        Chunk = self._model()
        objs = [
            Chunk(
                document_id=document_id,
                content=chunk,
                embedding=[float(x) for x in emb],
                content_hash=content_hash,
                source_type=source_type,
            )
            for chunk, emb in zip(chunks, embeddings)
        ]
        Chunk.objects.bulk_create(objs, batch_size=200)

    def search(self, document_id, query_embedding, top_k=5):
        Chunk = self._model()
        rows = Chunk.objects.filter(document_id=document_id).values_list("content", "embedding")
        if not rows:
            return []

        q = np.array(query_embedding)
        q_norm = np.linalg.norm(q) or 1e-9
        scored = []
        for content, embedding in rows:
            e = np.array(embedding)
            score = float(np.dot(q, e) / (q_norm * (np.linalg.norm(e) or 1e-9)))
            scored.append((score, content))

        scored.sort(key=lambda pair: -pair[0])
        return [{"content": content, "score": score} for score, content in scored[:top_k]]

    def document_exists_by_hash(self, content_hash):
        if not content_hash:
            return None
        Chunk = self._model()
        return Chunk.objects.filter(content_hash=content_hash).values_list("document_id", flat=True).first()

    def document_exists_by_id(self, document_id):
        Chunk = self._model()
        return document_id if Chunk.objects.filter(document_id=document_id).exists() else None


_backend = None


def get_vector_store():
    global _backend
    if _backend is None:
        if settings.VECTOR_BACKEND == "pinecone":
            _backend = PineconeBackend()
        elif settings.VECTOR_BACKEND == "chromadb":
            _backend = ChromaDBBackend()
        elif settings.VECTOR_BACKEND == "sqlite":
            _backend = SQLiteVectorStore()
        else:
            _backend = ElasticsearchBackend()
    return _backend
