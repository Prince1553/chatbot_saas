import json

from django.conf import settings

from chatbot.services.gemini_embeddings import embed_query
from chatbot.services.gemini_llm import ask_gemini, generate_clarification
from chatbot.services.vector_store import get_vector_store
from chatbot.services.redis_cache import get_semantic_cache, _client

MAX_HISTORY = 6


# ---------------------------------------------------------------------------
# Conversation history lives in Redis (not a Python dict) so it survives
# restarts and works correctly behind multiple Django/gunicorn workers.
# ---------------------------------------------------------------------------
def _history_key(session_id, document_id):
    return f"history:{session_id}:{document_id}"


def get_history(session_id, document_id):
    if not session_id:
        return []
    raw = _client().lrange(_history_key(session_id, document_id), -MAX_HISTORY, -1)
    return [json.loads(m) for m in raw]


def append_history(session_id, document_id, question, answer):
    if not session_id:
        return
    key = _history_key(session_id, document_id)
    r = _client()
    r.rpush(key, json.dumps({"role": "user", "content": question}))
    r.rpush(key, json.dumps({"role": "assistant", "content": answer}))
    r.ltrim(key, -MAX_HISTORY, -1)
    r.expire(key, 6 * 60 * 60)


def keyword_overlap_score(question, contents):
    q_words = set(w.lower() for w in question.split() if len(w) > 2)
    if not q_words:
        return 0.0
    hits = sum(1 for c in contents if any(w in c.lower() for w in q_words))
    return hits / max(len(contents), 1)


def answer_question(document_id, question, session_id=None, messages=None):
    """Returns (answer, route) where route is one of:
    exact_cache_hit | semantic_cache_hit | clarification | llm | no_results
    """
    cache = get_semantic_cache()
    identity = f"{document_id} chatbot"
    messages = messages if messages is not None else get_history(session_id, document_id)

    # ---- STEP 1: exact-string cache (normalized question match) -----------
    exact = cache.get_exact(question, document_id)
    if exact is not None:
        cache.increment_hit(document_id, question)
        append_history(session_id, document_id, question, exact)
        return exact, "exact_cache_hit"

    # ---- STEP 2: embed the question, check semantic cache ------------------
    question_embedding = embed_query(question)

    semantic_hit = cache.get_semantic(question_embedding, document_id)
    if semantic_hit is not None:
        answer, score, matched_q = semantic_hit
        append_history(session_id, document_id, question, answer)
        return answer, "semantic_cache_hit"

    # ---- STEP 3: cache miss -> retrieve from the vector store ---------------
    store = get_vector_store()
    results = store.search(document_id, question_embedding, top_k=5)

    if not results:
        fallback = "I couldn't find relevant information to answer your question."
        return fallback, "no_results"

    match_score = keyword_overlap_score(question, [r["content"] for r in results])

    class Chunk:
        def __init__(self, content, score):
            self.content, self.score = content, score

    chunks_with_scores = [Chunk(r["content"], r["score"]) for r in results]

    if match_score == 0.0:
        clarification = generate_clarification(question, chunks_with_scores, identity)
        cache.add_semantic(question, question_embedding, clarification, document_id)
        cache.add_exact(question, clarification, document_id)
        return clarification, "clarification"

    answer, _updated_messages = ask_gemini(chunks_with_scores, question, identity, messages)

    # ---- STEP 4: write-through into both caches, ready for next time --------
    cache.add_semantic(question, question_embedding, answer, document_id)
    cache.add_exact(question, answer, document_id)

    append_history(session_id, document_id, question, answer)
    return answer, "llm"
