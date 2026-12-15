"""Live literature search over all of Europe PMC / PubMed (not only open access).

Returns abstracts as LangChain Documents with citation metadata, so they can be
ranked and cited exactly like local document chunks. Open-access, Creative
Commons articles are flagged so their full text can be added to the knowledge base.
"""
import html
import re
from concurrent.futures import ThreadPoolExecutor

import requests
from langchain_core.documents import Document
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

EUROPE_PMC_SEARCH = "https://www.ebi.ac.uk/europepmc/webservices/rest/search"
PAGE_SIZE = 1000  # Europe PMC maximum per request (200 results = one request)
TIMEOUT = 45      # full ("core") records can take Europe PMC a while to return

# retry transient failures (timeouts, 429/5xx) so one slow response doesn't lose the search
_session = requests.Session()
_session.mount("https://", HTTPAdapter(max_retries=Retry(
    total=1, connect=1, read=1, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504),
    allowed_methods=("GET",))))

STOPWORDS = set("""a an and are as at be before by can could do does for from how in into is it its of on or
should the their there these this to was what when where which who why will with would after during
patient patients recommended specific considerations consideration preparation important best one
manage managed management assess assessed associated given give used use role risk risks factors""".split())


def keywords(question):
    words = re.findall(r"[A-Za-z][A-Za-z0-9\-]+", question.lower())
    seen, terms = set(), []
    for w in words:
        if w not in STOPWORDS and len(w) > 2 and w not in seen:
            seen.add(w)
            terms.append(w)
    return terms


# Spelling variants and close synonyms searched together for one concept
SYNONYMS = {
    "anesthesia": ["anesthesia", "anaesthesia", "anesthetic", "anaesthetic"],
    "anaesthesia": ["anesthesia", "anaesthesia", "anesthetic", "anaesthetic"],
    "anesthetic": ["anesthesia", "anaesthesia", "anesthetic", "anaesthetic"],
    "robotic": ["robotic", "robot-assisted", "robotically"],
    "robot-assisted": ["robotic", "robot-assisted"],
    "thyroidectomy": ["thyroidectomy", "thyroid surgery"],
    "pneumoperitoneum": ["pneumoperitoneum", "insufflation"],
    "positioning": ["positioning", "position", "patient positioning"],
    "pelvic": ["pelvic", "gynecologic", "gynaecologic", "urologic", "colorectal"],
    "doacs": ["doac", "doacs", "direct oral anticoagulant", "direct oral anticoagulants"],
    "perioperative": ["perioperative", "preoperative", "intraoperative"],
    "preoperative": ["preoperative", "perioperative", "prehabilitation"],
}
# Context words dropped first when a query is broadened (the topic words are kept)
SOFT_TERMS = {"perioperative", "preoperative", "intraoperative", "postoperative", "surgery",
              "surgical", "robotic", "robot-assisted", "steep", "high-bleeding-risk"}
EVIDENCE_FILTER = ('(PUB_TYPE:"review" OR PUB_TYPE:"systematic-review" OR PUB_TYPE:"Meta-Analysis" '
                   'OR PUB_TYPE:"Practice Guideline" OR PUB_TYPE:"Guideline" '
                   'OR PUB_TYPE:"Consensus Development Conference" '
                   'OR TITLE:"guideline" OR TITLE:"consensus" OR TITLE:"review")')


def _concept(term):
    variants = SYNONYMS.get(term, [term])
    return "(" + " OR ".join(f'TITLE:"{v}" OR ABSTRACT:"{v}"' for v in variants) + ")"


def _build(terms, evidence_only=False):
    # each concept (the term or one of its synonyms) must appear in the title or abstract
    query = " AND ".join(_concept(t) for t in terms) + " AND HAS_ABSTRACT:y"
    return f"{query} AND {EVIDENCE_FILTER}" if evidence_only else query


def query_plan(terms):
    """Queries from most to least specific: reviews/guidelines on the topic, all terms,
    topic terms (+ robotic), topic terms only, then the last two terms."""
    core = [t for t in terms if t not in SOFT_TERMS] or terms
    robotic = [t for t in terms if t in ("robotic", "robot-assisted")]
    plan = [("reviews/guidelines", core + robotic, True), ("reviews/guidelines", core, True),
            ("all terms", terms, False), ("topic + robotic", core + robotic, False),
            ("topic", core, False), ("broad", terms[-2:], False)]
    seen, out = set(), []
    for label, t, ev in plan:
        key = (tuple(t), ev)
        if t and key not in seen:
            seen.add(key)
            out.append((label, t, ev))
    return out


def _query(terms, max_results, evidence_only=False):
    """Fetch up to max_results records (cursorMark paging beyond one page)."""
    query = _build(terms, evidence_only)
    results, cursor = [], "*"
    while len(results) < max_results:
        try:
            r = _session.get(EUROPE_PMC_SEARCH, params={
                "query": query, "format": "json", "resultType": "core", "cursorMark": cursor,
                "pageSize": min(PAGE_SIZE, max_results - len(results))}, timeout=TIMEOUT)
            r.raise_for_status()
            data = r.json()
        except requests.RequestException:
            if results:
                break  # keep the pages already fetched
            raise
        page = data.get("resultList", {}).get("result", [])
        results.extend(page)
        next_cursor = data.get("nextCursorMark")
        if not page or not next_cursor or next_cursor == cursor:
            break
        cursor = next_cursor
    return results


# Methods text describes what a study did, not what clinicians should do: leave it out.
METHODS_HEADING = re.compile(
    r"method|design|setting|participants|exposure|intervention|outcomes? (and )?measure|measurement"
    r"|data (sources?|extraction)|study selection|statistical|eligibility|search strategy", re.I)
KEEP_HEADING = re.compile(r"result|finding|conclusion", re.I)
INLINE_METHODS = re.compile(
    r"(?:\(\d\)\s*)?\b(?:(?:Materials?|Patients?|Subjects?) and )?(?:Methods?|METHODS?|Methodology)\s*:"
    r".*?(?=(?:\(\d\)\s*)?\b(?:Results?|RESULTS?|Findings|FINDINGS|Conclusions?|CONCLUSIONS?)\s*:)", re.S)


def strip_methods(abstract_html):
    """Drop methods sections of structured abstracts; unstructured ones are returned as is."""
    parts = re.split(r"<h4>(.*?)</h4>", abstract_html or "", flags=re.S)
    text = parts[0]
    for heading, body in zip(parts[1::2], parts[2::2]):
        if METHODS_HEADING.search(heading) and not KEEP_HEADING.search(heading):
            continue
        text += f" {heading}: {body}"
    return INLINE_METHODS.sub(" ", text)


def evidence_type(title, pub_types=()):
    text = " ".join([title or "", *pub_types]).lower()
    if re.search(r"guideline|consensus|recommendation|position statement", text):
        return "Guideline or consensus"
    if re.search(r"review|meta-analysis", text):
        return "Review article"
    return "Individual study"


def _clean(text):
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", text or "")).split())


def normalized_title(title):
    return re.sub(r"[^a-z0-9]+", " ", (title or "").lower()).strip()


def article_key(meta):
    """One key per article, whichever identifier is present (DOI, PMID, PMCID, title)."""
    for field in ("doi", "pmid", "pmcid"):
        if meta.get(field):
            return f"{field}:{str(meta[field]).lower()}"
    return "title:" + normalized_title(meta.get("title") or meta.get("source"))


def search_europe_pmc(question, max_results=200, exclude_pmcids=()):
    """Search all of Europe PMC / PubMed with progressively broader queries (run in
    parallel), merge them most-specific-first, and deduplicate by DOI / PMID / PMCID /
    normalized title. Articles whose full text is already indexed are skipped."""
    plan = query_plan(keywords(question))
    if not plan:
        return []

    def attempt(step):
        _, t, ev = step
        try:
            return _query(t, max_results, ev)
        except requests.RequestException as e:
            return e

    with ThreadPoolExecutor(len(plan)) as pool:
        batches = list(pool.map(attempt, plan))
    if all(isinstance(x, Exception) for x in batches):
        raise batches[0]

    exclude = {p.upper() for p in exclude_pmcids if p}
    merged, seen_ids, evidence_count = [], set(), 0
    for level, ((label, _, ev), batch) in enumerate(zip(plan, batches)):
        if isinstance(batch, Exception):
            continue
        for item in batch:
            if ev and evidence_count >= max_results // 2:
                break  # reviews/guidelines fill at most half, so topic-specific studies still fit
            ids = {f"doi:{item['doi'].lower()}" if item.get("doi") else None,
                   f"pmid:{item['pmid']}" if item.get("pmid") else None,
                   f"pmcid:{item['pmcid'].lower()}" if item.get("pmcid") else None,
                   "title:" + normalized_title(_clean(item.get("title")))} - {None}
            if ids & seen_ids or (item.get("pmcid") or "").upper() in exclude:
                continue
            seen_ids |= ids
            evidence_count += ev
            merged.append((level, label, item))
    docs = []
    for level, label, item in merged[:max_results]:
        abstract = _clean(strip_methods(item.get("abstractText")))
        if not abstract:
            continue
        pmcid, pmid = item.get("pmcid"), item.get("pmid")
        url = (f"https://europepmc.org/article/PMC/{pmcid}" if pmcid
               else f"https://europepmc.org/article/MED/{pmid}" if pmid else "")
        journal = (item.get("journalInfo") or {}).get("journal", {}).get("title", "")
        title = _clean(item.get("title"))
        license_ = (item.get("license") or "").lower()
        docs.append(Document(page_content=f"{title}. {abstract}", metadata={
            "source": title, "page_label": "abstract", "url": url, "journal": journal,
            "year": item.get("pubYear", ""), "pmcid": pmcid or "", "pmid": pmid or "",
            "doi": item.get("doi", ""), "query_level": level, "query": label,
            "reusable": bool(pmcid) and item.get("isOpenAccess") == "Y" and license_.startswith("cc"),
            "origin": "Europe PMC (live)",
            "evidence": evidence_type(title, (item.get("pubTypeList") or {}).get("pubType", []))}))
    return docs
