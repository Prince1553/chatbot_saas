"""
Runs once, right after a document finishes indexing:
  1. Ask Gemini for the ~20 questions a visitor is most likely to ask.
  2. For each one, run the real retrieval + answer pipeline (so the cached
     answer is identical in quality to a live answer).
  3. Embed the question with Gemini and store {question, embedding, answer}
     straight into the Redis semantic + exact cache.
  4. Save the question list itself so it can be shown as clickable
     "suggested question" chips in the widget.

NOTE: this runs synchronously inside the ingest request in this reference
implementation. For a production SaaS with larger documents, move this into
a Celery task (`warm_up_faqs.delay(...)`) so /ingest returns immediately and
the FAQ cache fills in the background — the Document.faqs_ready flag already
exists for the frontend to poll ("chatbot is finishing setup...").
"""

from django.conf import settings

from chatbot.services.gemini_embeddings import embed_query
from chatbot.services.gemini_llm import generate_faq_questions
from chatbot.services.redis_cache import get_semantic_cache
from chatbot.services.chat_pipeline import answer_question


def warm_up_faqs(document_id, doc_name, sample_text):
    cache = get_semantic_cache()

    questions = generate_faq_questions(doc_name, sample_text, n=settings.NUM_AUTO_FAQS)
    if not questions:
        return

    for question in questions:
        try:
            # Runs the *real* pipeline once at ingest time only. Since the cache is
            # empty for this doc, this always falls through to retrieval + LLM —
            # exactly like a real first-time visitor question would.
            answer, _route = answer_question(document_id, question, session_id=None, messages=None)
        except Exception:
            continue  # skip a single bad question rather than aborting the whole warm-up

    # Store the ranked question list itself for the "suggested question" chips.
    cache.seed_faqs(document_id, questions)
