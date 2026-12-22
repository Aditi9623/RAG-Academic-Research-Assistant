"""Metadata and lexical citation validation (screening only, not NLI)."""
import re
from pathlib import Path
import pandas as pd

_LB, _RB, _BS = chr(91), chr(93), chr(92)
_SRC = "Source:"
_STOP = {
    "the", "and", "for", "with", "from", "that", "this", "are", "was", "were",
    "into", "their", "they", "have", "has", "been", "using", "based", "paper",
    "study", "can", "may", "not", "also", "more", "than", "such", "which",
}
_SOURCE_BLOCK = re.compile(
    _BS + _LB + _SRC + r"\s*([^" + _BS + _RB + r"]+)" + _BS + _RB
)
_NUM_MAP = re.compile(
    r"^" + _BS + _LB + r"(\d+)" + _BS + _RB + r"\s+("
    + _BS + _LB + _SRC + r"\s*[^" + _BS + _RB + r"]+" + _BS + _RB + r")$"
)
_NUM_REF = re.compile(_BS + _LB + r"(\d+)" + _BS + _RB)
_SHORT_CITE = re.compile(
    _BS + _LB + r"([^,\s" + _BS + _LB + _BS + _RB + r"]+),\s*"
    + r"(abstract|p\.\s*\d+|page\s*\d+)" + _BS + _RB,
    flags=re.IGNORECASE,
)

_SKIP_EXACT = {
    "sources:",
    "author-stated research gaps:",
    "author-stated future directions:",
}
_SKIP_PREFIXES = (
    "Evidence fallback (Qwen",
    "The retrieved academic literature",
    "These points summarize",
    "Challenges and future directions",
    "The selected evidence ",
    "The retrieved passages do not",
    "Author-stated challenges",
)

def normalize_doi(value):
    s = str(value or "").strip()
    if s.casefold() in {"", "nan", "none"}:
        return ""
    return re.sub(r"^https?://(?:dx\.)?doi\.org/", "", s, flags=re.I).rstrip("/").casefold()

def _clean(value):
    s = re.sub(r"\s+", " ", str(value or "")).strip()
    return "" if s.casefold() in {"nan", "none"} else s

def _norm_page(value):
    return re.sub(r"\.0$", "", _clean(value))

def _parse_source_fields(label):
    m = _SOURCE_BLOCK.search(label)
    if not m:
        return {}
    fields = {}
    for part in m.group(1).split(";"):
        if ":" in part:
            k, v = part.split(":", 1)
            fields[k.strip().casefold()] = _clean(v)
    return fields

def _tokens(text):
    words = re.findall(r"[a-z0-9]+", str(text or "").casefold())
    return {w for w in words if len(w) > 2 and w not in _STOP}

def load_active_catalog(base_dir=None):
    root = Path(base_dir) if base_dir else Path(__file__).resolve().parents[1]
    meta_p = root / "dataset" / "processed" / "papers_metadata.csv"
    chunks_p = root / "dataset" / "processed" / "chunks.csv"
    meta_df = pd.read_csv(meta_p, dtype=str, keep_default_na=False) if meta_p.is_file() else None
    chunks_df = pd.read_csv(chunks_p, dtype=str, keep_default_na=False) if chunks_p.is_file() else None
    return meta_df, chunks_df

def validate_citations(answer_or_claims, evidence, catalog_df=None, chunks_df=None):
    """Validate inline and numbered citations against evidence & catalog."""
    ev_list = [e for e in (evidence or []) if isinstance(e, dict)]
    ev_by_pid, ev_by_chunk = {}, {}
    for e in ev_list:
        pid = _clean(e.get("paper_id"))
        cid = _clean(e.get("chunk_id"))
        if pid:
            ev_by_pid.setdefault(pid, []).append(e)
        if cid:
            ev_by_chunk.setdefault(cid, []).append(e)

    cat_by_pid = {}
    if catalog_df is not None and not catalog_df.empty and "paper_number" in catalog_df.columns:
        for _, r in catalog_df.iterrows():
            num = _clean(r.get("paper_number"))
            if num.isdigit():
                cat_by_pid[f"P{int(num):03d}"] = r.to_dict()

    chunk_index = {}
    if chunks_df is not None and not chunks_df.empty and "chunk_id" in chunks_df.columns:
        for _, r in chunks_df.iterrows():
            cid = _clean(r.get("chunk_id"))
            if cid:
                chunk_index[cid] = r.to_dict()

    source_map = {}
    lines = []
    if isinstance(answer_or_claims, str):
        for raw in answer_or_claims.splitlines():
            line = raw.strip()
            if not line:
                continue
            nm = _NUM_MAP.match(line)
            if nm:
                source_map[nm.group(1)] = nm.group(2)
                continue
            if line.lower() in _SKIP_EXACT or line.startswith(_SKIP_PREFIXES):
                continue
            lines.append(line)
    else:
        for item in (answer_or_claims or []):
            t = _clean(item.get("text") if isinstance(item, dict) else item)
            if t:
                lines.append(t)

    citations, claims, issues = [], [], []
    valid_cites = flagged_cites = missing_claims = lex_supported = 0

    for line in lines:
        inline = _SOURCE_BLOCK.findall(line)
        labels = [f"{_LB}{_SRC} {body}{_RB}" for body in inline]
        body = _SOURCE_BLOCK.sub("", line)
        short_cites = _SHORT_CITE.findall(body)
        body = _SHORT_CITE.sub("", body)
        for n in _NUM_REF.findall(body):
            if n in source_map:
                labels.append(source_map[n])
            else:
                issues.append(f"Unresolved numbered citation {_LB}{n}{_RB}.")
                flagged_cites += 1
        claim_text = re.sub(r"^(?:[-*>]\s*)+", "", _NUM_REF.sub("", body)).strip().strip('"')

        if not labels and not short_cites:
            missing_claims += 1
            claims.append({"claim": claim_text[:180], "status": "missing_citation", "lexical_overlap": 0.0})
            issues.append(f"Claim missing citation: {claim_text[:80]}")
            continue

        matched_ev = []
        for lbl in labels:
            fields = _parse_source_fields(lbl)
            pid = fields.get("paper id", "")
            cid = fields.get("chunk id", "")
            page = _norm_page(fields.get("page", ""))
            doi = normalize_doi(fields.get("doi", ""))
            errs = []
            if pid not in ev_by_pid:
                errs.append(f"unknown_paper_id:{pid or 'blank'}")
            else:
                candidates = ev_by_chunk[cid] if cid and cid in ev_by_chunk else ev_by_pid[pid]
                if cid and cid not in ev_by_chunk:
                    errs.append(f"unknown_chunk_id:{cid}")
                elif cid and any(_clean(c.get("paper_id")) != pid for c in ev_by_chunk[cid]):
                    errs.append(f"chunk_paper_mismatch:{cid}")
                if page and all(_norm_page(c.get("page", c.get("page_number"))) != page for c in candidates):
                    errs.append(f"page_mismatch:{page}")
                if doi and all(normalize_doi(c.get("doi")) != doi for c in candidates if normalize_doi(c.get("doi"))):
                    errs.append(f"doi_mismatch_evidence:{doi}")
                matched_ev.extend(candidates)

            if cat_by_pid and pid in cat_by_pid:
                cat_doi = normalize_doi(cat_by_pid[pid].get("doi", ""))
                if doi and cat_doi and doi != cat_doi:
                    errs.append(f"doi_mismatch_catalog:{doi}")
            elif cat_by_pid and pid.startswith("P") and pid[1:].isdigit():
                errs.append(f"paper_not_in_catalog:{pid}")

            if chunk_index and cid and cid in chunk_index:
                cr = chunk_index[cid]
                if _clean(cr.get("paper_id")) != pid:
                    errs.append(f"chunk_catalog_paper_mismatch:{cid}")
                if page and _norm_page(cr.get("page_number", cr.get("page"))) != page:
                    errs.append(f"chunk_catalog_page_mismatch:{page}")

            ok = not errs
            if ok:
                valid_cites += 1
            else:
                flagged_cites += 1
                issues.extend(f"{pid or 'unknown'}: {e}" for e in errs)
            citations.append({"paper_id": pid, "chunk_id": cid, "page": page, "doi": doi, "valid": ok, "errors": errs})

        for raw_pid, raw_loc in short_cites:
            pid = _clean(raw_pid)
            loc = _clean(raw_loc).casefold()
            page_digits = re.sub(r"\D+", "", loc) if loc != "abstract" else ""
            page = page_digits if page_digits else ""
            errs = []
            if pid not in ev_by_pid:
                errs.append(f"unknown_paper_id:{pid or 'blank'}")
            else:
                candidates = ev_by_pid[pid]
                if page and all(_norm_page(c.get("page", c.get("page_number"))) != page for c in candidates):
                    errs.append(f"page_mismatch:{page}")
                matched_ev.extend(candidates)
            if cat_by_pid and pid.startswith("P") and pid[1:].isdigit() and pid not in cat_by_pid:
                errs.append(f"paper_not_in_catalog:{pid}")
            ok = not errs
            if ok:
                valid_cites += 1
            else:
                flagged_cites += 1
                issues.extend(f"{pid or 'unknown'}: {e}" for e in errs)
            citations.append({"paper_id": pid, "chunk_id": "", "page": page or loc, "doi": "", "valid": ok, "errors": errs})

        overlap_text = re.sub(r"^\*\*[^*]+\*\*:?\s*", "", claim_text)
        c_terms = _tokens(overlap_text or claim_text)
        ev_terms = set().union(*(_tokens(e.get("text", "")) for e in matched_ev)) if matched_ev else set()
        ov = round(len(c_terms & ev_terms) / len(c_terms), 3) if c_terms else 0.0
        status = (
            "supported_lexical" if (ov >= 0.5 and matched_ev)
            else ("partial_review" if (ov >= 0.25 and matched_ev) else "low_overlap_review")
        )
        if status == "supported_lexical":
            lex_supported += 1
        claims.append({"claim": claim_text[:180], "status": status, "lexical_overlap": ov})

    return {
        "summary": {
            "total_claims": len(claims),
            "citations_checked": valid_cites + flagged_cites,
            "valid_citations": valid_cites,
            "flagged_citations": flagged_cites,
            "missing_citation_claims": missing_claims,
            "lexical_supported_claims": lex_supported,
            "verification_scope": "lexical_and_metadata_screening_only; not semantic entailment/NLI",
        },
        "citations": citations,
        "claims": claims,
        "issues": issues,
    }
