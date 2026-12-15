import csv
import os
import re

import numpy as np
import streamlit as st
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter

import fetch_open_access
import ingest
import literature


load_dotenv()

DB_FAISS_PATH = ingest.DB_FAISS_PATH
UPLOAD_PATH = os.path.join(ingest.DATA_PATH, "uploads")
SOURCES_CSV = fetch_open_access.SOURCES_CSV
FALLBACK = "Not found in the provided sources."

LIVE_MAX_RESULTS = 200     # abstracts fetched from Europe PMC / PubMed per question
LIVE_TOP_ABSTRACTS = 20    # best-matching abstracts (by embedding) that compete with KB chunks
AUTO_TOPIC = "Auto-added (live search)"
AUTO_GROW_MAX = 3          # open-access full texts added to the KB per question
MAX_PASSAGES_PER_ARTICLE = 2   # so one article cannot fill the whole context
# small ranking bonus: higher-level evidence and more specific queries come first
EVIDENCE_BONUS = {"Guideline or consensus": 0.06, "Review article": 0.04, "Individual study": 0.0}
SPECIFICITY_BONUS = 0.01       # per query level (most specific query = highest bonus)
ORIGIN_LABELS = {"knowledge base": "Local Knowledge Base", "live literature": "Live Literature",
                 "knowledge base + live literature": "Hybrid (Local Knowledge Base + Live Literature)"}

CUSTOM_PROMPT_TEMPLATE = """
You are an educational preoperative information assistant for robotic surgery.

Answer the clinician's question using ONLY the information provided in the context below.

Rules:
1. Do not use outside knowledge.
2. If the answer is not supported by the provided context, reply exactly:
   "Not found in the provided sources."
3. Do not invent facts or recommendations.
4. Do not provide patient-specific medication doses or make treatment decisions.
5. Keep the answer concise, clear, and clinically structured.
6. When appropriate, use bullet points.
7. Do not include small talk.
8. Start the answer directly. Do not begin with phrases such as
   "Based on the provided context", "According to the context",
   or similar wording.

Context:
{context}

Question:
{question}

Answer:
"""

# Live literature answers come from study abstracts; never repeat their drug doses
LIVE_PROMPT_TEMPLATE = CUSTOM_PROMPT_TEMPLATE.replace(
    "8. Start the answer directly.",
    "8. Do not state any medication dose, dosing regimen, concentration or infusion rate, "
    "even if the context reports one; name the medication or intervention only.\n"
    "9. Each passage starts with its type in square brackets. Only passages marked "
    "[Guideline or consensus], [Review article] or [Curated document] may support a recommendation. "
    "Write every statement taken from an [Individual study] as 'One study reported ...', and never "
    "present what its authors did, measured or administered as advice. Do not copy the brackets.\n"
    "10. Start the answer directly."
)


# Generation settings (values as evaluated); GROQ_MODEL and GROQ_MAX_TOKENS may be set in .env
GROQ_DEFAULT_MODEL = "qwen/qwen3.8-27b"
GROQ_DEFAULT_MAX_TOKENS = "900"  # Groq on-demand tier: 1,000 output tokens per minute
GROQ_TEMPERATURE = 0
# Reasoning models may emit a <think>...</think> block before the answer; it is never shown
REASONING_BLOCK = re.compile(r"<think>[\s\S]*?</think>")


@st.cache_resource
def get_embedding_model():
    """Sentence-transformer shared by the stored index and the live abstracts (cached)."""
    return HuggingFaceEmbeddings(model_name=ingest.EMBEDDING_MODEL)


@st.cache_resource
def get_vectorstore():
    """The FAISS index written by ingest.py (cached; cleared after the index grows).
    Deserialization is allowed because the index files are produced locally by ingest.py."""
    return FAISS.load_local(folder_path=DB_FAISS_PATH, embeddings=get_embedding_model(),
                            allow_dangerous_deserialization=True)


def render_prompt(template, context, question):
    """Fill a prompt template's {context} and {question} slots."""
    return PromptTemplate.from_template(template).format(context=context, question=question)


def groq_settings():
    """Keyword arguments for the Groq chat model, read from the environment at call time."""
    return {
        "model": os.getenv("GROQ_MODEL", GROQ_DEFAULT_MODEL),
        "temperature": GROQ_TEMPERATURE,
        "max_tokens": int(os.getenv("GROQ_MAX_TOKENS", GROQ_DEFAULT_MAX_TOKENS)),
        "api_key": os.getenv("GROQ_API_KEY"),
    }


def load_llm():
    """Groq-hosted chat model used for every answer."""
    return ChatGroq(**groq_settings())


def strip_reasoning(text):
    """Drop any reasoning block and surrounding whitespace from a model reply."""
    return REASONING_BLOCK.sub("", text).strip()


def passage_type(doc):
    m = doc.metadata
    if m.get("evidence"):
        return m["evidence"]
    if m.get("section"):  # full-text article (XML)
        return literature.evidence_type(m.get("title"))
    return "Curated document"


def not_methods(metadata):
    """Retrieval filter: skip the methods sections of full-text articles."""
    return not re.search(r"\bmethod(s|ology)?\b", metadata.get("section") or "", re.I)


def answer_from_docs(question, docs, template):
    """Same "stuff" step as RetrievalQA: join the passages and ask the LLM once."""
    labelled = template == LIVE_PROMPT_TEMPLATE
    context = "\n\n".join(
        f"[{passage_type(d)}] {d.page_content}" if labelled else d.page_content for d in docs)
    reply = load_llm().invoke(render_prompt(template, context, question))
    return strip_reasoning(reply.content)


def rank_by_similarity(question, docs, top_n):
    """Embed the question and every abstract; keep the top_n by cosine similarity plus a
    small bonus for guidelines/reviews and for results of more specific queries."""
    emb = get_embedding_model()
    q = np.array(emb.embed_query(question))
    d = np.array(emb.embed_documents([doc.page_content for doc in docs]))
    scores = d @ q / (np.linalg.norm(d, axis=1) * np.linalg.norm(q) + 1e-9)
    levels = max((doc.metadata.get("query_level", 0) for doc in docs), default=0)
    scores = scores + np.array([
        EVIDENCE_BONUS.get(doc.metadata.get("evidence"), 0.0)
        + SPECIFICITY_BONUS * (levels - doc.metadata.get("query_level", levels))
        for doc in docs])
    order = np.argsort(-scores)[:top_n]
    return [docs[i] for i in order]


def is_live(doc):
    return doc.metadata.get("origin") == "Europe PMC (live)"


def doc_key(doc):
    """Article identity for deduplication: DOI / PMID / PMCID / normalized title, or file."""
    m = doc.metadata
    if is_live(doc):
        return literature.article_key(m)
    return os.path.basename((m.get("source") or "").replace("\\", "/"))


def cap_per_article(docs, k=5, per_article=MAX_PASSAGES_PER_ARTICLE):
    """Keep ranked order, at most per_article passages from any one article/file."""
    counts, out = {}, []
    for d in docs:
        key = doc_key(d)
        if counts.get(key, 0) < per_article:
            counts[key] = counts.get(key, 0) + 1
            out.append(d)
        if len(out) == k:
            break
    return out


def unique_sources(docs):
    return len({doc_key(d) for d in docs})


def choose_template(docs):
    """Any journal article (live abstract or XML full text) gets the no-dose, attributed prompt."""
    articles = any(is_live(d) or d.metadata.get("section") for d in docs)
    return LIVE_PROMPT_TEMPLATE if articles else CUSTOM_PROMPT_TEMPLATE


def kb_only_answer(question, live_error=""):
    docs = cap_per_article(get_vectorstore().max_marginal_relevance_search(
        question, k=10, fetch_k=30, filter=not_methods))
    result = answer_from_docs(question, docs, choose_template(docs))
    return {"result": result, "sources": docs, "origin": "knowledge base",
            "live_found": 0, "live_candidates": [], "live_error": live_error,
            "unique_sources": unique_sources(docs)}


def answer_question(question, use_live_search=True):
    """Knowledge base only, or (default) knowledge base + live literature together.

    Hybrid mode: up to LIVE_MAX_RESULTS abstracts are fetched from all of Europe PMC /
    PubMed, ranked against the question by embedding similarity, and the best ones
    compete with the best knowledge-base chunks in one MMR selection; a single LLM call
    answers from the winning passages."""
    if not use_live_search:
        return kb_only_answer(question)

    try:
        # articles already indexed as full text are not fetched again as abstracts
        live_docs = literature.search_europe_pmc(question, max_results=LIVE_MAX_RESULTS,
                                                 exclude_pmcids=indexed_pmcids())
    except Exception as e:  # live search is best-effort: answer from the knowledge base
        return kb_only_answer(question, f"literature search failed ({type(e).__name__})")

    if not live_docs:
        return kb_only_answer(question, "no matching articles found")

    try:
        live_top = rank_by_similarity(question, live_docs, LIVE_TOP_ABSTRACTS)
        # Same chunking as the knowledge base keeps the prompt within Groq's input-token limit
        live_chunks = RecursiveCharacterTextSplitter(
            chunk_size=ingest.CHUNK_SIZE, chunk_overlap=ingest.CHUNK_OVERLAP
        ).split_documents(live_top)
        kb_chunks = get_vectorstore().similarity_search(question, k=20, fetch_k=60, filter=not_methods)

        # fresh copies without ids: stored chunks have ids, live chunks have None, and FAISS
        # rejects the mixture as duplicates
        pooled = [Document(page_content=d.page_content, metadata=d.metadata)
                  for d in kb_chunks + live_chunks]
        pool = FAISS.from_documents(pooled, get_embedding_model())
        selected = cap_per_article(pool.max_marginal_relevance_search(question, k=10, fetch_k=30))
    except Exception as e:
        return kb_only_answer(question, f"could not combine literature results ({type(e).__name__}: {e})")

    has_live = any(is_live(d) for d in selected)
    has_kb = any(not is_live(d) for d in selected)
    result = answer_from_docs(question, selected, choose_template(selected))

    origin = ("knowledge base + live literature" if has_live and has_kb
              else "live literature" if has_live else "knowledge base")
    # Only open-access articles actually cited in an answer may be added to the KB;
    # nothing is added from refused / out-of-scope questions
    candidates = ([d for d in selected if d.metadata.get("reusable")]
                  if result != FALLBACK else [])
    return {"result": result, "sources": selected, "origin": origin,
            "live_found": len(live_docs), "live_candidates": candidates, "live_error": "",
            "unique_sources": unique_sources(selected)}


def indexed_pmcids():
    if not os.path.exists(SOURCES_CSV):
        return set()
    with open(SOURCES_CSV, encoding="utf-8") as f:
        return {row["pmcid"] for row in csv.DictReader(f)}


def grow_knowledge_base(candidates, max_articles=AUTO_GROW_MAX):
    """Download open-access (Creative Commons) full texts found by live search and
    append them to the local index, so the knowledge base grows with use."""
    have = indexed_pmcids()
    pmcids = []
    for d in candidates:
        pmcid = d.metadata.get("pmcid")
        if pmcid and pmcid not in have and pmcid not in pmcids:
            pmcids.append(pmcid)
    saved, log = 0, []
    for pmcid in pmcids:
        if saved >= max_articles:
            break
        try:
            status = fetch_open_access.download(pmcid, topic=AUTO_TOPIC)
        except Exception as e:
            status = f"{pmcid}: skipped ({e})"
        log.append(status)
        saved += ": saved " in status
    summary = None
    if saved:
        summary = ingest.build_or_update(embedding_model=get_embedding_model())
        get_vectorstore.clear()
    return {"added": saved, "log": log, "summary": summary}


PREVIEW_CHARS = 300  # length of the passage preview shown under each source


def page_of(meta):
    """Page label of a PDF passage: 'page_label', else 'page', else N/A."""
    for field in ("page_label", "page"):
        if field in meta:
            return meta[field]
    return "N/A"


def source_heading(number, doc):
    """One bold heading per cited article or file (live abstract, XML section or PDF page)."""
    meta = doc.metadata
    if is_live(doc):
        link = f" · [open article]({meta['url']})" if meta.get("url") else ""
        return (f"**Source {number}: {meta.get('source')}** ({meta.get('journal')}, {meta.get('year')})"
                f" — {meta.get('evidence', 'article')} abstract{link}")
    if meta.get("section"):
        name = meta.get("title") or os.path.basename(meta["source"])
        return f"**Source {number}: {name}** — Section: {meta['section']}"
    name = os.path.basename(meta.get("source", "Unknown source"))
    return f"**Source {number}: {name} — Page {page_of(meta)}**"


def preview(doc):
    return f"{doc.page_content.strip()[:PREVIEW_CHARS]}..."


def show_sources(source_docs):
    """Sources grouped per article, each with the previews of its retrieved passages."""
    by_article = {}
    for doc in source_docs:
        by_article.setdefault(doc_key(doc), []).append(doc)

    with st.expander(f"📚 View Document Sources ({len(by_article)} unique)"):
        for number, passages in enumerate(by_article.values(), start=1):
            st.markdown(source_heading(number, passages[0]))
            for doc in passages:
                st.caption(preview(doc))


# -----------------------------
# Conversation and error display
# -----------------------------
HISTORY_KEY = "chat_history"
CAPACITY_MESSAGE = "The Groq model is temporarily over capacity. Please wait a minute and ask again."


def chat_history():
    """(role, markdown) turns of this browser session, oldest first."""
    return st.session_state.setdefault(HISTORY_KEY, [])


def show_turn(role, markdown):
    """Display one turn and remember it, so it is re-drawn on the next Streamlit rerun."""
    st.chat_message(role).markdown(markdown)
    chat_history().append((role, markdown))


def report_error(exc):
    """Quota and capacity problems of the Groq API get specific notices; anything else is shown as is."""
    detail = str(exc)
    kind = ("quota" if "rate_limit" in detail or "429" in detail
            else "capacity" if "503" in detail or "over capacity" in detail else "other")
    if kind == "quota":
        st.error(f"Groq rate limit error: {detail}")
    elif kind == "capacity":
        st.warning(CAPACITY_MESSAGE)
    else:
        st.error(f"Unexpected error: {detail}")


def main():

    st.title("Robotic Surgery Preoperative Assistant")

    st.info(
        "Educational prototype for preoperative robotic-surgery information. "
        "Answers combine the local knowledge base with live PubMed / Europe PMC literature "
        "(switchable in the sidebar), always cite their sources, and are not a substitute "
        "for clinical judgment or institutional guidelines."
    )

    # -----------------------------
    # Sidebar
    # -----------------------------
    with st.sidebar:

        st.header("Knowledge Base")

        manifest = ingest.load_manifest()

        if manifest:
            st.markdown(
                f"**{len(manifest)} documents · "
                f"{sum(m['chunks'] for m in manifest.values()):,} chunks indexed**"
            )

            titles = {}
            sources_csv = os.path.join(ingest.DATA_PATH, "open_access", "SOURCES.csv")
            if os.path.exists(sources_csv):
                with open(sources_csv, encoding="utf-8") as f:
                    titles = {row["file"]: f"{row['title']} ({row['journal']}, {row['year']})"
                              for row in csv.DictReader(f)}

            with st.expander("Indexed documents"):
                names = [titles.get(os.path.basename(p), os.path.basename(p)) for p in manifest]
                for name in sorted(names, key=str.lower):
                    st.caption(name)

        # Add new PDFs: saved under data/uploads/ and appended to the index
        uploads = st.file_uploader(
            "Add PDFs to the knowledge base",
            type="pdf",
            accept_multiple_files=True
        )

        if uploads and st.button("Index uploaded PDFs"):
            os.makedirs(UPLOAD_PATH, exist_ok=True)

            for f in uploads:
                with open(os.path.join(UPLOAD_PATH, os.path.basename(f.name)), "wb") as out:
                    out.write(f.getbuffer())

            with st.spinner("Indexing..."):
                summary = ingest.build_or_update(embedding_model=get_embedding_model())

            get_vectorstore.clear()
            st.success(
                f"Indexed {len(summary['added'])} file(s). "
                f"Knowledge base: {summary['documents']} documents, {summary['chunks']:,} chunks."
            )

            for path, error in summary["skipped"]:
                st.warning(f"Could not read {os.path.basename(path)}: {error}")

        st.divider()

        st.header("Live Literature Search")

        use_live_search = st.toggle(
            "Search all of PubMed / Europe PMC with every question",
            value=True
        )

        st.markdown("Status: **" + ("ON — hybrid mode" if use_live_search
                                       else "OFF — local knowledge base only") + "**")

        auto_grow = st.toggle(
            "Auto-add cited open-access articles to the knowledge base",
            value=False,
            disabled=not use_live_search
        )

        st.caption(
            f"Every question searches the local knowledge base and up to "
            f"{LIVE_MAX_RESULTS} PubMed / Europe PMC abstracts (synonyms, progressively "
            f"broader queries, guidelines and reviews first, duplicates removed); the best "
            f"passages from both are combined into one answer. If auto-add is on, Creative "
            f"Commons open-access articles cited in an answer (up to {AUTO_GROW_MAX}) are "
            f"downloaded and indexed; nothing is added from refused questions."
        )

        st.divider()

        st.header("Example Questions")

        st.markdown("""
- What preoperative preparation is recommended before robotic prostatectomy?
- What are the anesthesia considerations for pneumoperitoneum and steep Trendelenburg?
- How should DOACs be managed before high-bleeding-risk surgery?
- What positioning risks are associated with robotic pelvic surgery?
""")

        st.divider()

        st.header("Scope")

        st.caption(
            "Educational prototype for preoperative robotic-surgery information. "
            "Uses the local knowledge base and live PubMed / Europe PMC literature. "
            "Not intended for diagnosis or treatment decisions."
        )

    # -----------------------------
    # Chat history
    # -----------------------------
    for role, markdown in chat_history():
        st.chat_message(role).markdown(markdown)

    question = st.chat_input("Ask a preoperative robotic-surgery question")
    if not question:
        return

    # -----------------------------
    # User question
    # -----------------------------
    show_turn("user", question)
    try:
        spinner = ("Searching the knowledge base and PubMed / Europe PMC..."
                   if use_live_search else "Searching the knowledge base...")
        with st.spinner(spinner):
            answer = answer_question(question, use_live_search)

        result = answer["result"]

        if use_live_search and answer["live_error"]:
            st.caption(f"Literature search unavailable: {answer['live_error']}; "
                       f"answered from the local knowledge base only.")

        if answer["result"] != FALLBACK:
            searched = (f" · {answer['live_found']} articles retrieved from PubMed / Europe PMC"
                        if use_live_search and not answer["live_error"] else "")
            result = (
                f"_Answer origin: {ORIGIN_LABELS[answer['origin']]} · "
                f"{answer['unique_sources']} unique source(s){searched}._\n\n" + result
            )
        elif use_live_search and not answer["live_error"]:
            result += (f"\n\n_{answer['live_found']} articles retrieved from PubMed / "
                       f"Europe PMC; none supported an answer._")

        show_turn("assistant", result)

        if answer["sources"] and answer["result"] != FALLBACK:
            show_sources(answer["sources"])

        if use_live_search and auto_grow and answer["live_candidates"]:
            with st.spinner("Adding open-access articles to the knowledge base..."):
                grown = grow_knowledge_base(answer["live_candidates"])
            if grown["added"]:
                s = grown["summary"]
                st.success(
                    f"Newly indexed: {grown['added']} open-access article(s) "
                    f"(knowledge base now {s['documents']} documents, {s['chunks']:,} chunks)."
                )
            else:
                st.caption("Auto-add: no new open-access articles to index for this answer.")

    except Exception as exc:  # shown in the chat area; the app keeps running
        report_error(exc)


if __name__ == "__main__":
    main()
