# Django Embeddable Document/URL Chatbot — Redis cache + Gemini embeddings

Rebuilds your `auto_chat` FastAPI+Streamlit prototype as a proper Django backend with:

- **Django** instead of FastAPI/Streamlit
- **Redis** for the exact + semantic answer cache, per-question hit counters, and the
  20 auto-generated FAQ list (was an in-memory Python dict before — now survives
  restarts and works across multiple gunicorn workers)
- **Gemini embeddings** (`gemini-embedding-001`, `output_dimensionality=768` = the
  "small" variant) instead of local `sentence-transformers`
- **SQLite, Elasticsearch, Pinecone, or ChromaDB** as the vector store — switch
  with one setting (`VECTOR_BACKEND=sqlite|elasticsearch|pinecone|chromadb`),
  rest of the code doesn't change. `sqlite` is pure Python with zero native
  dependencies (safest — recommended default, especially on Windows); the
  others need a running service (or, for chromadb, a native binary).
- **One-line embeddable widget**: `/api/ingest/` returns a `<script>` tag the
  customer pastes into their site; it renders a floating chat bubble → iframe

## How the caching flow works (matches what you described)

1. `POST /api/ingest/` (file or URL) → extract text → chunk → embed with Gemini →
   write into Elasticsearch/Pinecone → **immediately** generate ~20 likely
   questions with Gemini, run each through the real answer pipeline, embed each
   question, and store `{question, embedding, answer}` into Redis. This all
   happens before the customer's first real visitor ever asks anything.
2. `POST /api/chat/` for a live question:
   - **Step 1 — exact cache**: normalized-string lookup in Redis (`O(1)`).
   - **Step 2 — semantic cache**: embed the question, cosine-compare against
     every cached embedding for that document, return the best match if it's
     above `SEMANTIC_CACHE_THRESHOLD` (default `0.92`).
   - **Step 3 — miss** → retrieve chunks from the vector store → Gemini
     generates the answer → the new `{question, embedding, answer}` is written
     into both caches so the *next* person asking something similar gets an
     instant, free answer.
   - Every cache hit increments a Redis hit-counter per question
     (`HINCRBY cache:hits:{doc_id} {question_hash}`) — this is the number you
     asked about, to eventually see which questions are asked most and decide
     what to always keep warm / pre-generate for future documents.
3. Every response also returns `suggested_questions`: the 2 FAQ questions with
   the highest hit-count that this session hasn't already asked, so the widget
   can show them as clickable chips instead of making the user type.

## Project layout

```
chatbot_saas/          Django project settings/urls
chatbot/
  models.py            Document, ChatLog (Postgres/SQLite — durable audit trail)
  views.py              /api/ingest/, /api/chat/, /api/embed-code/<id>/, /widget/<id>/
  services/
    gemini_embeddings.py   Gemini embedding wrapper ("small" 768-dim vectors)
    gemini_llm.py           Gemini chat + clarification + FAQ-question generator
    vector_store.py         Elasticsearch backend + Pinecone backend, one interface
    redis_cache.py          exact cache, semantic cache, hit counters, FAQ store
    extraction.py            PDF / DOCX / URL text extraction + chunking
    ingestion.py             glue: extract -> embed -> index -> warm FAQ cache
    faq_warmup.py            generates + pre-caches the 20 starter Q&As
    chat_pipeline.py         the cache-first -> retrieval -> LLM flow above
  tasks.py               optional Celery version of the FAQ warm-up
  templates/chatbot/widget_chat.html   the iframe's chat UI
  static/chatbot/widget.js              the single script tag customers embed
```

## Running it

```bash
pip install -r requirements.txt
cp .env.example .env        # fill in GEMINI_API_KEY, ES or Pinecone creds, REDIS_URL
python manage.py migrate
python manage.py runserver
```

Make sure Redis and (Elasticsearch or Pinecone) are reachable at the URLs in `.env`.

### Ingest a document
```bash
curl -X POST http://localhost:8000/api/ingest/ -F "file=@hotel_brochure.pdf"
# -> {"document_id": "pdf_ab12...", "embed_code": "<script src=... data-doc-id=... ></script>"}
```

### Ingest a URL
```bash
curl -X POST http://localhost:8000/api/ingest/ -d "url=https://example.com"
```

### Embed on any website
Paste the returned `embed_code` before `</body>`:
```html
<script src="http://localhost:8000/static/chatbot/widget.js"
        data-doc-id="pdf_ab12..." data-api-base="http://localhost:8000" async></script>
```
That's it — a chat bubble appears, opens an iframe, and talks to `/api/chat/`.

## Notes / production hardening
- Move `warm_up_faqs(...)` in `ingestion.py` to `chatbot.tasks.warm_up_faqs_task.delay(...)`
  (Celery) for large documents so `/api/ingest/` returns instantly (see `tasks.py`).
- `CORS_ALLOW_ALL_ORIGINS = True` and `X_FRAME_OPTIONS = "ALLOWALL"` are required
  for the widget to be embeddable/callable from arbitrary customer domains — lock
  these down to an allow-list of registered customer domains once you have
  per-customer accounts.
- Swap `SQLite` for Postgres in `settings.DATABASES` for real deployments —
  SQLite here is only for `Document`/`ChatLog` bookkeeping, not the hot path.
- `PineconeBackend.document_exists_by_hash` is a stub — the `Document.content_hash`
  column in the DB is the actual source of truth for dedup, already wired in
  `ingestion.py`.

## Windows + ChromaDB: native crash ("Windows fatal exception: access violation")

Some Windows setups crash the whole `runserver` process (no Python traceback
— just the process dying) when chromadb's Rust-backed engine runs `.add()` /
`.get()` / `.query()` — this happens in both "persistent" (embedded) and
"http" (separate server) modes, since chromadb's client itself uses the same
Rust core either way. This is a native bug in chromadb, not in this codebase.

**Fastest fix — switch to the `sqlite` backend.** It stores chunks + Gemini
embeddings as plain rows in your existing Django database (see the `Chunk`
model) and does similarity search as a brute-force cosine scan in pure
Python/numpy — no C-extension, no Rust binding, nothing that can crash like
this. Fine for MVP/small-to-medium scale (a few hundred documents):
```
VECTOR_BACKEND=sqlite
```
Then re-run migrations (adds the `Chunk` table) and restart:
```powershell
python manage.py migrate
python manage.py runserver
```

If you'd still rather use a dedicated vector database, `elasticsearch` has no
equivalent native-crash risk on Windows and is a drop-in swap
(`VECTOR_BACKEND=elasticsearch`).

<details>
<summary>Other things worth trying with chromadb specifically (optional)</summary>

1. Downgrade to the last pure-Python release (before the Rust rewrite) —
   needs Microsoft C++ Build Tools to compile `chroma-hnswlib` on Windows:
   ```powershell
   pip install chromadb==0.4.24
   ```
2. Run Chroma as a separate server process (`chroma run --path ./chroma_data
   --port 8001`, then `CHROMA_MODE=http` in `.env`) — isolates a crash to that
   process instead of Django, but as noted above this hasn't reliably avoided
   the crash on all machines either.
</details>
