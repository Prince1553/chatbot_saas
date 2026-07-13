from chatbot.models import Document
from chatbot.services.extraction import (
    extract_pdf_text, extract_docx_text, extract_url_text,
    split_text, content_hash, document_id_from_hash,
)
from chatbot.services.gemini_embeddings import embed_documents
from chatbot.services.vector_store import get_vector_store
from chatbot.services.faq_warmup import warm_up_faqs


def ingest_pdf(file_bytes, filename):
    h = content_hash(file_bytes)
    store = get_vector_store()

    existing = store.document_exists_by_hash(h) or _existing_by_hash_in_db(h)
    if existing:
        return existing, False   # False = not newly created

    document_id = document_id_from_hash(h, prefix="pdf")
    text = extract_pdf_text(file_bytes)
    return _finish_ingest(document_id, text, filename, "pdf", h)


def ingest_docx(file_bytes, filename):
    h = content_hash(file_bytes)
    store = get_vector_store()

    existing = store.document_exists_by_hash(h) or _existing_by_hash_in_db(h)
    if existing:
        return existing, False

    document_id = document_id_from_hash(h, prefix="docx")
    text = extract_docx_text(file_bytes)
    return _finish_ingest(document_id, text, filename, "docx", h)


def ingest_url(url, max_pages=1):
    document_id = document_id_from_hash(content_hash(url.encode()), prefix="url")
    store = get_vector_store()

    existing = store.document_exists_by_id(document_id) or _existing_by_id_in_db(document_id)
    if existing:
        return existing, False

    text = extract_url_text(url, max_pages=max_pages)
    return _finish_ingest(document_id, text, url, "url", None)


def _existing_by_hash_in_db(h):
    doc = Document.objects.filter(content_hash=h).first()
    return doc.document_id if doc else None


def _existing_by_id_in_db(document_id):
    doc = Document.objects.filter(document_id=document_id).first()
    return doc.document_id if doc else None


def _finish_ingest(document_id, text, name, source_type, content_hash_value):
    if not text or not text.strip():
        raise ValueError("No text could be extracted from this source.")

    chunks = split_text(text)
    embeddings = embed_documents(chunks)

    store = get_vector_store()
    store.index_chunks(
        document_id=document_id,
        chunks=chunks,
        embeddings=embeddings,
        source_type=source_type,
        content_hash=content_hash_value,
    )

    Document.objects.update_or_create(
        document_id=document_id,
        defaults={
            "name": name,
            "source_type": source_type,
            "content_hash": content_hash_value,
            "chunk_count": len(chunks),
        },
    )

    # Pre-warm cache: generate 20 likely questions + answers + embeddings right now,
    # so the very first real visitors already get instant cache hits.
    sample_text = "\n".join(chunks[:15])
    warm_up_faqs(document_id=document_id, doc_name=name, sample_text=sample_text)

    Document.objects.filter(document_id=document_id).update(faqs_ready=True)

    return document_id, True
