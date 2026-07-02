"""
File loaders: PDF, HTML, Markdown -> plain text.
"""
import os
from pypdf import PdfReader
from bs4 import BeautifulSoup
import markdown as md_lib


def load_pdf(path: str) -> str:
    reader = PdfReader(path)
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages)


def load_html(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        soup = BeautifulSoup(f.read(), "html.parser")
    for tag in soup(["script", "style"]):
        tag.decompose()
    return soup.get_text(separator="\n")


def load_markdown(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        raw = f.read()
    html = md_lib.markdown(raw)
    soup = BeautifulSoup(html, "html.parser")
    return soup.get_text(separator="\n")


def load_file(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return load_pdf(path)
    elif ext in (".html", ".htm"):
        return load_html(path)
    elif ext in (".md", ".markdown", ".txt"):
        return load_markdown(path) if ext != ".txt" else open(path, encoding="utf-8", errors="ignore").read()
    else:
        raise ValueError(f"Unsupported file type: {ext}")


def discover_files(folder: str):
    exts = {".pdf", ".html", ".htm", ".md", ".markdown", ".txt"}
    out = []
    for root, _, files in os.walk(folder):
        for fname in files:
            if os.path.splitext(fname)[1].lower() in exts:
                out.append(os.path.join(root, fname))
    return sorted(out)
