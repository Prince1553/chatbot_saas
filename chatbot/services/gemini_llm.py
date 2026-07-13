import json
from django.conf import settings
from google import genai

_client = None


def _get_client():
    global _client
    if _client is None:
        _client = genai.Client(api_key=settings.GEMINI_API_KEY)
    return _client


def _build_context_prompt(identity, chunks_with_scores, question, messages):
    context_text = "\n\n---\n\n".join(c.content for c in chunks_with_scores) if chunks_with_scores else ""
    history_text = ""
    if messages:
        history_text = "\n".join(f"{m['role']}: {m['content']}" for m in messages)

    return f"""You are {identity}. Answer ONLY using the context below. If the answer
isn't in the context, say you don't have that information — do not make things up.

Conversation so far:
{history_text}

Context:
{context_text}

Question: {question}

Answer:"""


def ask_gemini(chunks_with_scores, question, identity, messages=None):
    prompt = _build_context_prompt(identity, chunks_with_scores, question, messages)
    client = _get_client()
    resp = client.models.generate_content(model=settings.GEMINI_CHAT_MODEL, contents=prompt)
    answer = resp.text.strip()

    updated_messages = list(messages or [])
    updated_messages.append({"role": "user", "content": question})
    updated_messages.append({"role": "assistant", "content": answer})
    return answer, updated_messages


def generate_clarification(question, chunks_with_scores, identity):
    client = _get_client()
    prompt = (
        f"You are {identity}. A user asked: \"{question}\", but nothing relevant was found "
        "in the knowledge base. Write one short, friendly sentence asking them to rephrase "
        "or be more specific. Do not guess an answer."
    )
    resp = client.models.generate_content(model=settings.GEMINI_CHAT_MODEL, contents=prompt)
    return resp.text.strip()


def generate_faq_questions(doc_name, sample_text, n=20):
    """Used right after ingestion to pre-warm the cache with the N questions a
    visitor is most likely to ask about this document."""
    client = _get_client()
    prompt = f"""Based on the document excerpt below (from "{doc_name}"), write the {n}
most likely questions a website visitor would ask a support chatbot about it.
Return ONLY a JSON array of {n} plain question strings, no numbering, no extra text.

Document excerpt:
{sample_text[:12000]}
"""
    resp = client.models.generate_content(model=settings.GEMINI_CHAT_MODEL, contents=prompt)
    raw = resp.text.strip()
    # Strip common markdown code-fence wrapping before parsing.
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw.split("\n", 1)[1] if "\n" in raw else raw
    try:
        questions = json.loads(raw)
        return [q.strip() for q in questions if isinstance(q, str) and q.strip()][:n]
    except Exception:
        # Fallback: one question per non-empty line
        lines = [l.strip("-• ").strip() for l in raw.splitlines() if l.strip()]
        return lines[:n]
