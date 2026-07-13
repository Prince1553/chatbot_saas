import hashlib
import io
import re

import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader
import docx


def extract_pdf_text(file_bytes: bytes) -> str:
    reader = PdfReader(io.BytesIO(file_bytes))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def extract_docx_text(file_bytes: bytes) -> str:
    document = docx.Document(io.BytesIO(file_bytes))
    return "\n".join(p.text for p in document.paragraphs)


def extract_url_text(url: str, max_pages: int = 1) -> str:
    """Single-page fetch shown here; plug your existing crawler
    (rag_v3/scraper.py) back in for subdomain/domain-wide scraping."""
    resp = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer"]):
        tag.decompose()
    return re.sub(r"\n{2,}", "\n", soup.get_text("\n")).strip()


def split_text(text: str, chunk_size: int = 800, overlap: int = 100):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        start = end - overlap
    return [c.strip() for c in chunks if c.strip()]


def content_hash(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()


def document_id_from_hash(h: str, prefix="doc") -> str:
    return f"{prefix}_{h[:16]}"
