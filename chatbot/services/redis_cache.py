"""
Redis replaces the old in-memory SimpleSemanticCache so the cache:
  - survives process restarts / works across multiple Django workers
  - tracks a per-question hit counter (used to decide future "always cache this" questions)
  - stores the 20 auto-generated FAQ questions per document for the suggestion chips
"""

import hashlib
import json

import numpy as np
import redis
from django.conf import settings

_pool = None


def _client():
    global _pool
    if _pool is None:
        _pool = redis.Redis.from_url(settings.REDIS_URL, decode_responses=True)
    return _pool


def _normalize(question: str) -> str:
    return " ".join(question.lower().strip().split())


def _qhash(question: str) -> str:
    return hashlib.md5(_normalize(question).encode("utf-8")).hexdigest()


class RedisSemanticCache:

    def __init__(self, similarity_threshold=None, max_size_per_doc=200):
        self.r = _client()
        self.similarity_threshold = similarity_threshold or settings.SEMANTIC_CACHE_THRESHOLD
        self.max_size_per_doc = max_size_per_doc

    # ---- key helpers -------------------------------------------------
    def _exact_key(self, doc_id, question):
        return f"cache:exact:{doc_id}:{_qhash(question)}"

    def _semantic_key(self, doc_id):
        return f"cache:semantic:{doc_id}"

    def _hits_key(self, doc_id):
        return f"cache:hits:{doc_id}"

    def _faq_key(self, doc_id):
        return f"cache:faq:{doc_id}"

    def _asked_key(self, session_id):
        return f"cache:asked:{session_id}"

    # ---- exact cache ---------------------------------------------------
    def get_exact(self, question, document_id):
        raw = self.r.get(self._exact_key(document_id, question))
        return json.loads(raw) if raw else None

    def add_exact(self, question, answer, document_id):
        self.r.set(self._exact_key(document_id, question), json.dumps(answer))

    # ---- semantic cache --------------------------------------------------
    @staticmethod
    def _cosine(a, b):
        a, b = np.array(a), np.array(b)
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1e-9
        return float(np.dot(a, b) / denom)

    def get_semantic(self, question_embedding, document_id):
        key = self._semantic_key(document_id)
        raw_items = self.r.lrange(key, 0, -1)
        if not raw_items:
            return None

        best_item, best_score = None, -1.0
        for raw in raw_items:
            item = json.loads(raw)
            score = self._cosine(question_embedding, item["embedding"])
            if score > best_score:
                best_score, best_item = score, item

        if best_score >= self.similarity_threshold:
            self.increment_hit(document_id, best_item["question"])
            return best_item["answer"], best_score, best_item["question"]
        return None

    def add_semantic(self, question, embedding, answer, document_id):
        key = self._semantic_key(document_id)
        entry = json.dumps({
            "question": question,
            "embedding": [float(x) for x in embedding],
            "answer": answer,
        })
        self.r.rpush(key, entry)
        if self.r.llen(key) > self.max_size_per_doc:
            self.r.lpop(key)

    # ---- hit counting (feeds the "shrink the cache to what people actually
    # ask" strategy) --------------------------------------------------------
    def increment_hit(self, document_id, question):
        self.r.hincrby(self._hits_key(document_id), _qhash(question), 1)

    def get_hit_counts(self, document_id):
        return {k: int(v) for k, v in self.r.hgetall(self._hits_key(document_id)).items()}

    # ---- FAQ pre-warm + suggestion chips -----------------------------------
    def seed_faqs(self, document_id, questions):
        key = self._faq_key(document_id)
        self.r.delete(key)
        if questions:
            self.r.rpush(key, *questions)

    def get_faqs(self, document_id):
        return self.r.lrange(self._faq_key(document_id), 0, -1)

    def get_suggestions(self, document_id, session_id, n=None):
        """Return up to n FAQ questions, ranked by historical hit count, that
        this session hasn't already asked/clicked."""
        n = n or settings.NUM_SUGGESTIONS
        faqs = self.get_faqs(document_id)
        hits = self.get_hit_counts(document_id)
        asked = self.r.smembers(self._asked_key(session_id))

        scored = [
            (hits.get(_qhash(q), 0), q)
            for q in faqs
            if _qhash(q) not in asked
        ]
        scored.sort(key=lambda pair: -pair[0])
        return [q for _, q in scored[:n]]

    def mark_asked(self, session_id, question, ttl_seconds=6 * 60 * 60):
        key = self._asked_key(session_id)
        self.r.sadd(key, _qhash(question))
        self.r.expire(key, ttl_seconds)

    def clear_document(self, document_id):
        self.r.delete(
            self._semantic_key(document_id),
            self._hits_key(document_id),
            self._faq_key(document_id),
        )


_cache = None


def get_semantic_cache():
    global _cache
    if _cache is None:
        _cache = RedisSemanticCache()
    return _cache
