"""Index every PDF under data/ into the FAISS vector store.

    python create_memory_for_llm.py            # add new PDFs (incremental)
    python create_memory_for_llm.py --rebuild  # re-embed everything
"""
import sys

from ingest import build_or_update

summary = build_or_update(rebuild="--rebuild" in sys.argv)
print(f"Mode: {summary['mode']}")
print(f"Files indexed this run: {len(summary['added'])}")
for path, error in summary["skipped"]:
    print(f"Skipped (unreadable): {path} - {error}")
print(f"Knowledge base: {summary['documents']} documents, {summary['chunks']} chunks")
