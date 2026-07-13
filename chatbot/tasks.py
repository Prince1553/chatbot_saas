"""
Optional: move FAQ pre-warming to Celery so /api/ingest/ returns instantly even
for a 300-page PDF, instead of blocking on 20 LLM calls.

Setup:
  pip install celery
  celery -A chatbot_saas worker -l info      # run alongside Django

Then in ingestion.py, replace the direct call:
    warm_up_faqs(document_id=document_id, doc_name=name, sample_text=sample_text)
with:
    from chatbot.tasks import warm_up_faqs_task
    warm_up_faqs_task.delay(document_id, name, sample_text)

The frontend can poll Document.faqs_ready (already a model field) to show
"finishing setup..." until the 20 questions are cached.
"""

from celery import shared_task

from chatbot.services.faq_warmup import warm_up_faqs
from chatbot.models import Document


@shared_task
def warm_up_faqs_task(document_id, doc_name, sample_text):
    warm_up_faqs(document_id=document_id, doc_name=doc_name, sample_text=sample_text)
    Document.objects.filter(document_id=document_id).update(faqs_ready=True)
