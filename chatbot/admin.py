from django.contrib import admin
from .models import Document, ChatLog, Chunk

admin.site.register(Document)
admin.site.register(ChatLog)
admin.site.register(Chunk)
