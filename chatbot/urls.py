from django.urls import path
from chatbot import views

urlpatterns = [
    path("", views.home_page, name="home"),
    path("upload/", views.upload_page, name="upload-page"),
    path("dashboard/", views.dashboard_page, name="dashboard"),
    path("api/ingest/", views.ingest_view, name="ingest"),
    path("api/chat/", views.chat_view, name="chat"),
    path("api/embed-code/<str:document_id>/", views.embed_code_view, name="embed-code"),
    path("widget/<str:document_id>/", views.widget_page, name="widget-page"),
]
