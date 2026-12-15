# Knowledge-base sources (metadata only)

No document text is distributed. This folder holds the metadata needed to obtain the sources yourself and check that you have the same files.

| File | Content |
|---|---|
| `SOURCES_original_pdfs.csv` | The 6 curated PDFs. For each: required local file name, title, authors or organization, year, DOI, PMID/PMCID, publisher, licence, access route, expected SHA-256, pages and chunks |
| `open_access/SOURCES.csv` | The 34 Creative Commons JATS-XML articles: file name, title, authors, journal, year, DOI, PMCID, licence, topic and Europe PMC URL. `scripts/rebuild_open_access.py` reads this file |
| `manifest_reference.json` | Reference copy of the final index manifest: relative path, SHA-256, indexed units and chunks per file, plus the totals (40 documents, 432 indexed units, 2,619 chunks) |

## Obtaining the six curated PDFs

Save each PDF under `data/` with the exact `required_local_file` name.

| ID | Source | Access |
|---|---|---|
| C1 | Day et al., *Eur. Urol. Oncol.*, 2026, doi:10.1016/j.euo.2025.12.008 | **Subscription / institutional access** (Elsevier) |
| C2 | Palma-Zamora et al., *Front. Surg.*, 2022, doi:10.3389/fsurg.2022.944561 | Open access, CC BY (PMC9551271) |
| C3 | Barud et al., *Anaesthesiol. Intensive Ther.*, 2025, doi:10.5114/ait/203168 | Open access, CC BY-NC-SA (PMC12210366) |
| C4 | Tourinho-Barbosa et al., *Arab J. Urol.*, 2018, doi:10.1016/j.aju.2017.11.005 | Open access, CC BY-NC-ND (PMC6104661) |
| C5 | Thompson et al., 2024 AHA/ACC perioperative guideline, *Circulation*, doi:10.1161/CIR.0000000000001285 | Free to read on the journal site; not openly licensed |
| C6 | Douketis et al., ACCP antithrombotic guideline, *CHEST*, 2022, doi:10.1016/j.chest.2022.07.025 | **Subscription / institutional access** (Elsevier) |

**Versions differ by download route.** The publisher PDF and the PMC PDF of the same article can be different files, with different SHA-256 hashes and chunk counts. Use the publisher PDF from the DOI link where possible, and compare the hashes in `SOURCES_original_pdfs.csv`.

## Rebuilding

```bash
python scripts/rebuild_open_access.py          # 34 XML files into data/open_access/
python create_memory_for_llm.py --rebuild      # FAISS index + manifest in vectorstore/db_faiss/
```

An exact match with the original snapshot is not guaranteed, because external records, PDF versions and libraries can change.
