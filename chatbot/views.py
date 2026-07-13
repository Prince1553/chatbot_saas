import json
import uuid

from django.conf import settings
from django.http import JsonResponse, HttpResponseBadRequest
from django.shortcuts import render, get_object_or_404
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_POST, require_GET

from chatbot.models import Document, ChatLog
from chatbot.services.ingestion import ingest_pdf, ingest_docx, ingest_url
from chatbot.services.chat_pipeline import answer_question
from chatbot.services.redis_cache import get_semantic_cache


@require_GET
def home_page(request):
    return render(request, "chatbot/home.html", {"active": "home"})


@require_GET
def upload_page(request):
    return render(request, "chatbot/upload.html", {"active": "upload"})


@require_GET
def dashboard_page(request):
    cache = get_semantic_cache()
    documents = []
    for doc in Document.objects.order_by("-created_at"):
        hit_counts = cache.get_hit_counts(doc.document_id)
        documents.append({
            "document_id": doc.document_id,
            "name": doc.name,
            "source_type": doc.source_type,
            "chunk_count": doc.chunk_count,
            "faqs_ready": doc.faqs_ready,
            "hit_count": sum(hit_counts.values()),
            "embed_code": _build_embed_snippet(doc.document_id),
        })
    return render(request, "chatbot/dashboard.html", {"active": "dashboard", "documents": documents})


# =========================================================
# 1) INGEST — PDF / DOCX upload OR website URL
#    Returns document_id + ready-to-paste embed snippet within seconds.
# =========================================================
@csrf_exempt
@require_POST
def ingest_view(request):
    try:
        if request.FILES.get("file"):
            f = request.FILES["file"]
            ext = f.name.rsplit(".", 1)[-1].lower()
            file_bytes = f.read()

            if ext == "pdf":
                document_id, created = ingest_pdf(file_bytes, f.name)
            elif ext == "docx":
                document_id, created = ingest_docx(file_bytes, f.name)
            else:
                return HttpResponseBadRequest("Only .pdf and .docx files are supported")

        elif request.POST.get("url"):
            url = request.POST["url"]
            max_pages = int(request.POST.get("max_pages", 1))
            document_id, created = ingest_url(url, max_pages=max_pages)

        else:
            return HttpResponseBadRequest("Provide either a 'file' or a 'url'")

        embed_code = _build_embed_snippet(document_id)

        return JsonResponse({
            "status": "success",
            "document_id": document_id,
            "newly_created": created,
            "embed_code": embed_code,
        })

    except ValueError as e:
        return JsonResponse({"status": "error", "detail": str(e)}, status=400)
    except Exception as e:
        return JsonResponse({"status": "error", "detail": str(e)}, status=500)


def _build_embed_snippet(document_id):
    return (
        f'<script src="{settings.WIDGET_BASE_URL}/static/chatbot/widget.js" '
        f'data-doc-id="{document_id}" '
        f'data-api-base="{settings.WIDGET_BASE_URL}" async></script>'
    )


@require_GET
def embed_code_view(request, document_id):
    get_object_or_404(Document, document_id=document_id)
    return JsonResponse({"document_id": document_id, "embed_code": _build_embed_snippet(document_id)})


# =========================================================
# 2) CHAT — cache-first Q&A + 2 clickable suggestions
# =========================================================
@csrf_exempt
@require_POST
def chat_view(request):
    try:
        body = json.loads(request.body.decode("utf-8"))
    except json.JSONDecodeError:
        return HttpResponseBadRequest("Invalid JSON body")

    document_id = body.get("document_id")
    question = (body.get("question") or "").strip()
    session_id = body.get("session_id") or str(uuid.uuid4())

    if not document_id or not question:
        return HttpResponseBadRequest("document_id and question are required")

    answer, route = answer_question(document_id, question, session_id=session_id)

    cache = get_semantic_cache()
    cache.mark_asked(session_id, question)
    suggestions = cache.get_suggestions(document_id, session_id)

    # Fire-and-forget durable log (kept out of the hot Redis path on purpose).
    try:
        doc = Document.objects.filter(document_id=document_id).first()
        if doc:
            ChatLog.objects.create(
                document=doc, session_id=session_id,
                question=question, answer=answer, route=route,
            )
    except Exception:
        pass

    return JsonResponse({
        "answer": answer,
        "route": route,
        "session_id": session_id,
        "suggested_questions": suggestions,
    })


# =========================================================
# 3) WIDGET PAGE — the iframe content injected into customer sites
# =========================================================
@require_GET
def widget_page(request, document_id):
    doc = get_object_or_404(Document, document_id=document_id)
    cache = get_semantic_cache()
    initial_suggestions = cache.get_faqs(document_id)[:settings.NUM_SUGGESTIONS]

    return render(request, "chatbot/widget_chat.html", {
        "document_id": document_id,
        "doc_name": doc.name,
        "api_base": settings.WIDGET_BASE_URL,
        "initial_suggestions_json": json.dumps(initial_suggestions),
    })
