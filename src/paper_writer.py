"""Synthesized full-paper draft writer.

Builds a readable research-paper draft from selected evidence:
paraphrased/synthesized prose, short numeric citations [1], [2],
deduplicated evidence across sections, proper gap points and a
single clean literature table. Never pastes full abstracts and
never puts Paper ID / Chunk ID / page metadata in the body.
"""

import re

_META_RE = re.compile(
    r"\[(?:Source|Paper ID|Chunk ID|Page|Authors|Year|DOI|URL)[^\]]*\]",
    re.IGNORECASE,
)


def _clean(v):
    s = _META_RE.sub("", str(v or ""))
    s = re.sub(r"\s+", " ", s).strip(" \t-–—\"'“”")
    return "" if s.lower() in ("nan", "none", "unknown", "not available") else s


def _sentences(text):
    text = _clean(text)
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", text)
    out = []
    for p in parts:
        p = p.strip()
        # Drop fragments, URLs, reference-like and metadata lines.
        if len(p) < 40 or len(p) > 420:
            continue
        if "http" in p or "doi.org" in p.lower():
            continue
        if re.search(r"\b(chunk id|paper id)\b", p, re.I):
            continue
        out.append(p)
    return out


def _paraphrase(sentence, limit=210):
    """Light, safe paraphrase: person/voice shifts + clause shortening."""
    s = _clean(sentence)
    s = re.sub(r"^(in this (paper|study|work|article)|this (paper|study|work|article))\s*,\s*",
               "", s, flags=re.I)
    repl = [
        (r"\bwe propose\b", "the authors propose"),
        (r"\bwe present\b", "the authors present"),
        (r"\bwe introduce\b", "the authors introduce"),
        (r"\bwe develop\b", "the authors develop"),
        (r"\bwe investigate\b", "the authors investigate"),
        (r"\bwe examine\b", "the authors examine"),
        (r"\bwe evaluate\b", "the authors evaluate"),
        (r"\bwe show\b", "the results show"),
        (r"\bwe demonstrate\b", "the results demonstrate"),
        (r"\bwe find\b", "the study finds"),
        (r"\bour approach\b", "the proposed approach"),
        (r"\bour method\b", "the proposed method"),
        (r"\bour framework\b", "the proposed framework"),
        (r"\bour system\b", "the proposed system"),
        (r"\bour model\b", "the proposed model"),
        (r"\bour results\b", "the reported results"),
        (r"\bour study\b", "the study"),
        (r"\bour work\b", "the study"),
        (r"\bthis paper\b", "the study"),
        (r"\bthis work\b", "the study"),
        (r"\bexperimental results show\b", "reported results indicate"),
        (r"\bthe results show\b", "the reported results indicate"),
        (r"\bthe findings demonstrate\b", "the evidence indicates"),
        (r"\bthe findings indicate\b", "the evidence suggests"),
        (r"\bresults show\b", "results indicate"),
    ]
    for pat, rep in repl:
        s = re.sub(pat, rep, s, flags=re.I)
    # Shorten at a clause boundary so no long verbatim block survives.
    if len(s) > limit:
        cut = s[:limit]
        for sep in ("; ", ", which ", ", and ", ", but ", " — ", " - "):
            idx = cut.rfind(sep)
            if idx > 90:
                cut = cut[:idx]
                break
        else:
            cut = cut.rsplit(" ", 1)[0]
        s = cut.rstrip(" ,;:")
    s = s.strip()
    if s:
        s = s[0].upper() + s[1:]
        if not s.endswith((".", "!", "?")):
            s += "."
    return s


def _key(item):
    doi = _clean(item.get("doi")).lower()
    if doi:
        return "doi:" + doi
    title = re.sub(r"\W+", " ", _clean(item.get("title")).lower()).strip()
    if title:
        return "title:" + title
    return "id:" + _clean(item.get("paper_id")).lower()


def _group_papers(evidence):
    papers, order = {}, []
    for item in evidence or []:
        if not isinstance(item, dict):
            continue
        text = _clean(item.get("text") or item.get("abstract"))
        title = _clean(item.get("title"))
        if not title and not text:
            continue
        k = _key(item)
        if k not in papers:
            papers[k] = {
                "title": title or "Untitled paper",
                "authors": _clean(item.get("authors")),
                "year": _clean(item.get("year")),
                "doi": _clean(item.get("doi")),
                "url": _clean(item.get("paper_url") or item.get("url")),
                "sentences": [],
                "_seen": set(),
            }
            order.append(k)
        p = papers[k]
        for field in ("authors", "year", "doi", "url"):
            if not p[field]:
                p[field] = _clean(item.get(field if field != "url" else "paper_url") or item.get(field))
        for sent in _sentences(text):
            norm = re.sub(r"\W+", " ", sent.lower()).strip()
            if norm and norm not in p["_seen"]:
                p["_seen"].add(norm)
                p["sentences"].append(sent)
    result = [papers[k] for k in order]
    for i, p in enumerate(result, 1):
        p["n"] = i
        p.pop("_seen", None)
    return result


_CATS = {
    "context": r"\b(challenge\w*|problem\w*|need\w*|important|growing|increasing|risk\w*|threat\w*|traditional|conventional|existing|current|evolved|difficult)\b",
    "method": r"\b(propos\w+|present\w*|introduc\w+|framework\w*|architecture\w*|model\w*|approach\w*|method\w*|system\w*|algorithm\w*|design\w*|develop\w+|implement\w+)\b",
    "finding": r"\b(result\w*|show\w*|demonstrat\w+|achiev\w+|improv\w+|effective\w*|outperform\w*|reduc\w+|enhanc\w+|finding\w*|evidence|performance|accuracy|indicat\w+)\b",
    "limitation": r"\b(limitation\w*|challenge\w*|however|remain\w*|future|lack\w*|difficult\w*|gap\w*|constraint\w*|scalab\w*|privacy|not (?:yet )?(?:evaluated|studied|standardised|standardized)|underexplored)\b",
}


def _pick(paper, category, used, fallback_index=None):
    """Pick the best unused sentence of a category from a paper."""
    best, best_score = "", 0
    for sent in paper["sentences"]:
        norm = re.sub(r"\W+", " ", sent.lower()).strip()
        if norm in used:
            continue
        score = 3 * len(re.findall(_CATS[category], sent, re.I))
        for other, pat in _CATS.items():
            if other != category:
                score -= len(re.findall(pat, sent, re.I))
        if score > best_score:
            best, best_score = sent, score
    if best:
        used.add(re.sub(r"\W+", " ", best.lower()).strip())
        return _paraphrase(best)
    if fallback_index is not None:
        for sent in paper["sentences"]:
            norm = re.sub(r"\W+", " ", sent.lower()).strip()
            if norm not in used:
                used.add(norm)
                return _paraphrase(sent)
    return ""


def _author_short(paper):
    authors = paper["authors"]
    if not authors:
        return f"Study [{paper['n']}]"
    if " et al" in authors.lower():
        return authors.split(" et al")[0].split()[-1] + " et al."
    parts = [p.strip() for p in re.split(r";|\band\b", authors) if p.strip()]
    first = parts[0]
    # "Surname, Firstname" (single comma) is one author; "A, B, C" is many.
    if first.count(",") >= 2:
        surname = first.split(",")[0].strip().split()[-1]
        return f"{surname} et al."
    if "," in first:
        surname = first.split(",")[0].strip().split()[-1]
    else:
        surname = first.split()[-1]
    return f"{surname} et al." if len(parts) > 1 else surname


_GAP_THEMES = [
    ("Limited real-world validation",
     r"\b(real[- ]world|deployment|production|pilot|field|practical|enterprise|organisation|organization)\b",
     "Much of the evidence comes from controlled or conceptual settings. Wider validation in live organisational environments, with operational constraints and real users, is still limited."),
    ("Lack of standard evaluation and benchmarks",
     r"\b(benchmark|metric|evaluation|measure|compar)\w*\b",
     "Studies report different metrics, datasets and success criteria, which makes results difficult to compare. A shared benchmark and common reporting protocol are still missing."),
    ("Scalability and performance under load",
     r"\b(scalab|performance|latency|overhead|large[- ]scale|throughput)\b",
     "Behaviour at large scale, including latency, cost and performance under heavy load, is not consistently examined across the selected studies."),
    ("Privacy, security and compliance concerns",
     r"\b(privacy|security|compliance|regulation|gdpr|risk|threat|attack)\b",
     "Privacy protection, regulatory compliance and resistance to new attack patterns need deeper treatment, especially where sensitive identity or user data is involved."),
    ("Interoperability and integration with existing systems",
     r"\b(interoperab|integration|legacy|existing system|migration|compatible)\b",
     "How the proposed approaches integrate with legacy infrastructure and heterogeneous platforms remains underexplored, which can block practical adoption."),
    ("Dataset diversity and generalisation",
     r"\b(dataset|data|generaliz|generalis|bias|diverse|representative)\b",
     "The underlying data and test settings are often narrow. More diverse datasets and cross-domain testing are needed before the findings can be generalised with confidence."),
    ("Human factors and usability",
     r"\b(user|human|usability|experience|adoption|trust|behaviou?r)\b",
     "User experience, administrator workload and organisational adoption receive less attention than technical design, even though they decide whether a solution is used in practice."),
    ("Cost and resource requirements",
     r"\b(cost|resource|budget|expensive|infrastructure)\b",
     "Implementation and operating costs are rarely reported in a comparable way, so decision-makers cannot judge cost-effectiveness from the current literature alone."),
]


def _gaps(topic, papers):
    corpus = {p["n"]: " ".join(p["sentences"]) for p in papers}
    scored = []
    for title, pat, body in _GAP_THEMES:
        hits = [n for n, txt in corpus.items() if re.search(pat, txt, re.I)]
        scored.append((len(hits), title, body, hits))
    # Themes mentioned by some but resolved by none first; keep stable order.
    scored.sort(key=lambda x: -x[0])
    chosen = scored[:6]
    lines = []
    for i, (_hits_count, title, body, hits) in enumerate(chosen, 1):
        cites = "".join(f"[{n}]" for n in hits[:3])
        lines.append(f"{i}. **{title}.** {body}" + (f" This concern is visible in the reviewed work {cites}." if cites else ""))
    return lines


def _cell(text, fallback, kind=""):
    """Short table summary, worded differently from the prose sections."""
    if not text:
        return fallback
    s = _clean(text)
    # Extract the core clause after the reporting verb.
    m = re.search(
        r"\b(?:propose|present|introduce|develop|advance|examine|show|demonstrate|"
        r"indicate|achieve|improve|reduce|enable)s?\b\s+(.+)", s, re.I)
    core = m.group(1) if m else s
    core = re.sub(r"^(that|the authors?|the study)\s+", "", core, flags=re.I)
    core = core.strip(" .")
    if len(core) > 140:
        core = core[:140].rsplit(" ", 1)[0].rstrip(" ,;:")
        core = re.sub(r"\s+(?:[A-Z]\.)+$", "", core)
    if not core:
        return fallback
    core = core[0].upper() + core[1:]
    prefix = {"Method": "", "Key Finding": "", "Limitation": ""}.get(kind, "")
    return (prefix + core + ".").replace("|", "/")


def build_synthesized_paper(topic, evidence, rewrite_fn=None):
    """Return markdown for a complete, readable paper draft."""
    topic = _clean(topic) or "Research Topic"
    papers = _group_papers(evidence)
    used = set()

    def maybe_rewrite(text):
        if not rewrite_fn or not text:
            return text
        try:
            out = _clean(rewrite_fn(text))
        except Exception:
            return text
        if len(out) < 60 or re.search(r"\b(chunk id|paper id)\b", out, re.I):
            return text
        return out

    n = len(papers)
    keywords = [w for w in re.findall(r"[A-Za-z][A-Za-z-]{2,}", topic)
                if w.lower() not in ("the", "and", "for", "with", "using", "based")][:6]

    # --- gather distinct material per section (no reuse) ---
    lit_paras, table_rows = [], []
    for p in papers:
        method = _pick(p, "method", used, fallback_index=0)
        finding = _pick(p, "finding", used)
        limit = _pick(p, "limitation", used)
        author = _author_short(p)
        para_parts = []
        if method:
            para_parts.append(method)
        if finding:
            para_parts.append(finding)
        if para_parts:
            body = para_parts[0]
            if len(para_parts) > 1:
                body += " In terms of outcomes, " + para_parts[1][0].lower() + para_parts[1][1:]
            lit_paras.append(
                f"{author} [{p['n']}] {'examine' if author.endswith('et al.') else 'examines'} \"{p['title']}\". " + body
            )
        table_rows.append((
            f"{author} ({p['year']})" if p["year"] else author,
            p["title"].replace("|", "/")[:140],
            _cell(method, f"Approach for {topic} described in the study.", "Method"),
            _cell(finding, "Findings relevant to the topic are reported in the study.", "Key Finding"),
            _cell(limit, "Limited to the reported setting; wider validation needed.", "Limitation"),
        ))

    intro_bits = []
    for p in papers[:4]:
        s = _pick(p, "context", used)
        if s:
            intro_bits.append(f"{s} [{p['n']}]")
    intro_bits = intro_bits[:2]

    gap_lines = _gaps(topic, papers)

    lines = [f"# {topic}", "",
             "> AI-drafted paper based on the selected sources. Review, edit and verify every claim and reference before submission.",
             "", "## Abstract", ""]
    lines.append(maybe_rewrite(
        f"This paper reviews the current literature on {topic} using {n} selected "
        f"source{'s' if n != 1 else ''}. It summarises the approaches proposed by earlier "
        "researchers, compares their methods, findings and limitations in a single "
        "literature table, and identifies the research gaps that remain open. Based on "
        "this analysis, the paper states the research problem clearly and proposes a "
        "systematic methodology for addressing it, so that future work in this area can "
        "be designed, evaluated and compared on a sound evidence base."
    ))
    lines += ["", "**Keywords:** " + (", ".join(keywords) if keywords else topic),
              "", "## 1. Introduction", ""]
    lines.append(
        f"{topic} has become an important area of research because it directly affects "
        "how modern systems are designed, secured and used in practice. As digital "
        "services grow, the weaknesses of traditional approaches become more visible, "
        "and researchers have responded with new architectures, models and frameworks. "
        "However, the findings are spread across many publications and are not always "
        "easy to compare."
    )
    if intro_bits:
        lines += ["", maybe_rewrite(" ".join(intro_bits[:3]))]
    lines += ["", "This paper brings the available evidence together. It reviews what "
              "earlier studies have proposed and found, compares them in one table, "
              "identifies the gaps that remain, and proposes a clear methodology for "
              "addressing those gaps.", "", "## 2. Literature Review", ""]
    if lit_paras:
        for para in lit_paras:
            lines += [para, ""]
    else:
        lines += [f"Published work on {topic} covers a range of methods and evaluation "
                  "approaches. The selected sources are compared below.", ""]
    lines += ["### Literature Table", "",
              "| Authors | Theme / Title | Method | Key Finding | Limitation |",
              "|---|---|---|---|---|"]
    if table_rows:
        for row in table_rows:
            lines.append("| " + " | ".join(row) + " |")
    else:
        lines.append(f"| Selected sources | {topic} | Literature review | Evidence collected for this draft | Add papers from Scholarly discovery or Uploaded PDFs |")

    lines += ["", "## 3. Research Gaps", "",
              "The review above shows clear progress, but several gaps remain open:", ""]
    for g in gap_lines:
        lines += [g, ""]

    lines += ["## 4. Problem Statement", "",
              f"Although progress has been made in {topic}, a solution that is "
              "comparable across studies, validated in real settings and practical to "
              "adopt is still missing. Researchers face inconsistent evaluation, limited "
              "validation and the open gaps identified above. This paper therefore "
              f"addresses the problem of how to study and improve {topic} in a "
              "systematic, evidence-based way that produces reliable and comparable results.",
              "", "## 5. Proposed Methodology", "",
              "The proposed work will be carried out in the following steps:", "",
              "1. **Literature collection:** Gather relevant papers from scholarly sources and organise them by theme, method and dataset.",
              "2. **Evidence extraction:** Extract objectives, methods, findings and limitations from each selected paper.",
              "3. **Comparison:** Build a literature comparison table so that approaches and results can be compared fairly.",
              "4. **Gap analysis:** Identify recurring gaps, challenges and future directions across the selected papers.",
              "5. **Design and implementation:** Develop the proposed approach based on the identified gaps.",
              "6. **Evaluation:** Evaluate the approach using suitable metrics and compare it against reported baselines.",
              "7. **Validation and reporting:** Verify claims against the sources and present results with limitations clearly stated.",
              "", "## 6. Expected Outcomes", "",
              f"The expected outcome is a clear understanding of the current state of "
              f"{topic}, a fair comparison of existing approaches, and a practical "
              "methodology that addresses the identified gaps. The work should help "
              "future researchers and practitioners choose suitable methods, datasets "
              "and evaluation practices with greater confidence.",
              "", "## 7. Conclusion", "",
              f"In conclusion, {topic} is a promising and actively developing research "
              "area. The literature shows meaningful progress in design and "
              "implementation, but important gaps in evaluation, validation and "
              "practical adoption remain. By combining a structured literature review, "
              "a comparison table, gap analysis and a clear methodology, this paper "
              "provides a strong foundation for further research and development.",
              "", "## References", ""]
    if papers:
        for p in papers:
            ref = ". ".join(x for x in (
                p["authors"], f"({p['year']})" if p["year"] else "", p["title"]) if x)
            if p["doi"]:
                ref += f". DOI: {p['doi']}"
            elif p["url"]:
                ref += f". {p['url']}"
            lines.append(f"{p['n']}. {ref}")
    else:
        lines.append("References will be added from the selected source papers.")
    return "\n".join(lines)
