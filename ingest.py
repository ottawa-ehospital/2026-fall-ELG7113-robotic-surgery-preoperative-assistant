"""Build and update the FAISS knowledge base from any number of PDFs.

Every PDF, and every open-access article saved as JATS XML (see
fetch_open_access.py), under data/ and its subfolders is indexed. A manifest records a
SHA-256 hash per file, so new PDFs are appended without re-embedding the rest.
If a file is changed or removed, the index is rebuilt from scratch.
"""
import hashlib
import json
import os
import re
from pathlib import Path

from defusedxml import ElementTree
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

DATA_PATH = "data"
DB_FAISS_PATH = "vectorstore/db_faiss"
MANIFEST_PATH = os.path.join(DB_FAISS_PATH, "manifest.json")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def get_embedding_model():
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def find_pdfs(root=DATA_PATH):
    """All indexable files: PDFs and JATS XML full-text articles."""
    return sorted(str(p) for p in Path(root).rglob("*") if p.is_file() and p.suffix.lower() in (".pdf", ".xml"))


# Back-matter that some articles place inside <body>; not useful as evidence
SKIP_SECTIONS = re.compile(r"reference|bibliograph|acknowledg|funding|conflict|competing interest|"
                           r"author contribution|data availability|abbreviation|supplementary", re.I)


def _text(element):
    return " ".join("".join(element.itertext()).split()) if element is not None else ""


def load_jats(path):
    """One Document per top-level section of a JATS article (abstract + body).
    The reference list lives in <back> and is deliberately not indexed."""
    root = ElementTree.parse(path).getroot()
    title = _text(root.find(".//article-title"))
    docs = []

    def add(section, content):
        if content:
            docs.append(Document(page_content=content, metadata={
                "source": path, "title": title, "section": section, "page_label": section}))

    add("Abstract", _text(root.find(".//abstract")))
    body = root.find(".//body")
    if body is not None:
        for child in body:
            if child.tag == "sec":
                section = _text(child.find("title")) or "Body"
                if not SKIP_SECTIONS.search(section):
                    add(section, _text(child))
            else:
                add("Body", _text(child))
    return docs


def load_manifest():
    if os.path.exists(MANIFEST_PATH):
        with open(MANIFEST_PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_manifest(manifest):
    os.makedirs(DB_FAISS_PATH, exist_ok=True)
    with open(MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)


def load_and_split(paths):
    """Return (chunks, per-file stats). Unreadable PDFs are skipped, not fatal."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks, stats, skipped = [], {}, []
    for path in paths:
        try:
            pages = load_jats(path) if path.lower().endswith(".xml") else PyPDFLoader(path).load()
        except Exception as e:  # corrupt or encrypted file
            skipped.append((path, str(e)))
            continue
        file_chunks = splitter.split_documents(pages)
        chunks.extend(file_chunks)
        stats[path] = {"pages": len(pages), "chunks": len(file_chunks)}
    return chunks, stats, skipped


def build_or_update(rebuild=False, embedding_model=None):
    """Bring the index in line with data/. Returns a summary dict."""
    current = {path: file_hash(path) for path in find_pdfs()}
    manifest = load_manifest()
    index_exists = os.path.exists(os.path.join(DB_FAISS_PATH, "index.faiss"))

    new = [p for p in current if p not in manifest]
    changed = [p for p in current if p in manifest and manifest[p]["sha256"] != current[p]]
    removed = [p for p in manifest if p not in current]
    full = rebuild or not index_exists or not manifest or changed or removed

    to_index = list(current) if full else new
    if not to_index:
        return {"mode": "unchanged", "added": [], "skipped": [], "documents": len(manifest),
                "chunks": sum(m["chunks"] for m in manifest.values())}

    embedding_model = embedding_model or get_embedding_model()
    chunks, stats, skipped = load_and_split(to_index)

    if full:
        db = FAISS.from_documents(chunks, embedding_model)
        manifest = {}
    else:
        db = FAISS.load_local(DB_FAISS_PATH, embedding_model, allow_dangerous_deserialization=True)
        if chunks:
            db.add_documents(chunks)
    db.save_local(DB_FAISS_PATH)

    for path, s in stats.items():
        manifest[path] = {"sha256": current[path], **s}
    save_manifest(manifest)
    return {"mode": "rebuilt" if full else "appended", "added": list(stats), "skipped": skipped,
            "documents": len(manifest), "chunks": db.index.ntotal}
