
import os
import re
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


# ============================================================
# PART 1: CONFIGURATION
# ============================================================

# Default is the small 0.5B model so the app fits Streamlit Community
# Cloud's free tier (limited RAM, CPU only). On a laptop/college PC with
# more RAM, set the QWEN_MODEL environment variable to
# "Qwen/Qwen2.5-1.5B-Instruct" to use the larger model, e.g.
#   Windows:  set QWEN_MODEL=Qwen/Qwen2.5-1.5B-Instruct
#   Mac/Linux: export QWEN_MODEL=Qwen/Qwen2.5-1.5B-Instruct
MODEL_NAME = os.environ.get("QWEN_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")

MAX_NEW_TOKENS = 256
SHORT_TAG_MAX_NEW_TOKENS = 140
MAX_EVIDENCE_ITEMS = 8
MAX_CHARS_PER_EVIDENCE = 1200

# The model loads only when answer generation is requested.
# This avoids loading Qwen just to import question_type().
_tokenizer = None
_model = None


# ============================================================
# QUESTION CLASSIFICATION
# ============================================================

def question_type(question):
    q = re.sub(r"\s+", " ", str(question or "").lower()).strip()

    # Specific intents must be checked before broad phrases
    # such as "what are".
    if any(term in q for term in [
        "long context", "long-context", "long contexts", "long-contexts",
        "super-long context", "super long context",
    ]):
        return "LONG_CONTEXT"

    if any(term in q for term in [
        "research gap", "research gaps",
        "gap in research", "future research",
        "research opportunity", "research opportunities",
        "open research question", "open research questions",
        "unresolved research question", "unresolved research questions",
        "unexplored", "underexplored",
    ]):
        return "RESEARCH_GAP"

    # Broad uploaded-paper analysis must take priority over a single
    # aspect such as limitations when several aspects are requested.
    analysis_facets = [
        r"research problem|problem statement",
        r"objectives?|aims?",
        r"methodolog(?:y|ies)|methods?",
        r"datasets?|data sets?",
        r"evaluation metrics?|performance metrics?",
        r"key findings?|findings?|results?",
        r"limitations?|challenges?",
        r"future work|future directions?",
    ]
    facet_count = sum(bool(re.search(pattern, q)) for pattern in analysis_facets)
    broad_analysis_request = any(term in q for term in [
        "analyze the uploaded",
        "analyse the uploaded",
        "analyze this paper",
        "analyse this paper",
        "summarize the research paper",
        "summarise the research paper",
        "analyze the research paper",
        "analyse the research paper",
    ])
    if facet_count >= 4 and (
        broad_analysis_request or "page-number citations" in q
    ):
        return "PAPER_ANALYSIS"

    if any(term in q for term in [
        "limitation", "limitations",
        "drawback", "drawbacks",
        "disadvantage", "disadvantages",
        "challenge", "challenges",
        "shortcoming", "shortcomings",
        "production-ready", "production ready", "production readiness",
        "production systems", "noisy or contradictory",
        "contradictory information", "retrieved noise",
    ]):
        return "LIMITATION"

    if any(term in q for term in [
        "evaluat", "evaluation", "metric", "metrics",
        "assess rag", "assessment of rag",
    ]):
        return "EVALUATION"

    if any(term in q for term in [
        "compare", "comparison", "difference between",
        "differentiate", "versus", " vs ",
    ]):
        return "COMPARISON"

    if any(term in q for term in [
        "dataset", "data set", "benchmark", "corpus",
    ]):
        return "DATASET"

    if any(term in q for term in [
        "evaluation metric", "evaluation metrics",
        "performance metric", "performance metrics",
        "accuracy", "precision", "recall", "f1 score",
    ]):
        return "METRIC"

    if any(term in q for term in [
        "method", "methods", "technique", "techniques",
        "algorithm", "algorithms", "approach", "approaches",
    ]):
        return "TECHNIQUE"


    if (
        q.startswith("define ")
        or "definition of" in q
        or "meaning of" in q
        or (
            (q.startswith("what is ") or q.startswith("what are "))
            and (
                bool(re.search(r"\b(?:retrieval[\s-]+augmented[\s-]+generation|rag)\b", q))
                or (
                    len(re.findall(r"[a-z0-9-]+", q)) <= 5
                    and not re.search(
                        r"\b(?:the|this|these|those|their|its|used|reported|best|main|key|"
                        r"difference|problem|result|finding|dataset|paper|papers|metric|"
                        r"accuracy|score|role|purpose|benefit|advantage|issue|type|types)\b",
                        q,
                    )
                )
            )
        )
    ):
        return "DEFINITION"

    if (
        q.startswith("how ")
        or "how does" in q
        or "how can" in q
        or "how is" in q
        or "how do" in q
    ):
        return "HOW"

    return "GENERAL"


# ============================================================
# TEXT CLEANING
# ============================================================

def clean_text(text):
    text = str(text or "")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ============================================================
# LOAD QWEN WHEN NEEDED
# ============================================================

def load_model():
    global _tokenizer, _model

    if _tokenizer is not None and _model is not None:
        return _tokenizer, _model

    print(f"Loading language model: {MODEL_NAME}")

    _tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    model_options = {"torch_dtype": "auto", "low_cpu_mem_usage": True}
    if torch.cuda.is_available():
        model_options["device_map"] = "auto"
    _model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        **model_options,
    )

    _model.eval()

    print("Language model loaded successfully.")

    return _tokenizer, _model


# ============================================================
# PREPARE RETRIEVED EVIDENCE
# Accepts the dictionaries created by rag_pipeline.py.
# ============================================================

def _diversify_by_chunk(evidence):
    primary, overflow, seen_chunks = [], [], set()
    for item in (evidence or []):
        cid = clean_text(item.get("chunk_id", "")) if isinstance(item, dict) else ""
        if cid and cid in seen_chunks:
            overflow.append(item)
        else:
            if cid:
                seen_chunks.add(cid)
            primary.append(item)
    return primary + overflow


def prepare_evidence(evidence):
    prepared = []

    for item in _diversify_by_chunk(evidence)[:MAX_EVIDENCE_ITEMS]:

        if isinstance(item, dict):
            text = clean_text(item.get("text", ""))

            if not text:
                continue

            title = clean_text(
                item.get("title", "Untitled paper")
            )

            paper_id = clean_text(
                item.get("paper_id", "Unknown")
            )

            page = clean_text(
                item.get("page", item.get("page_number", "Unknown"))
            )

            year = clean_text(item.get("year", ""))
            chunk_id = clean_text(item.get("chunk_id", ""))
            authors = clean_text(item.get("authors", ""))
            doi = clean_text(item.get("doi", ""))
            paper_url = clean_text(item.get("paper_url", ""))

            source = (
                f"[Source: {title}; "
                f"Paper ID: {paper_id}; Page: {page}"
            )

            if authors:
                source += f"; Authors: {authors}"
            if year:
                source += f"; Year: {year}"
            if chunk_id:
                source += f"; Chunk ID: {chunk_id}"
            if doi:
                source += f"; DOI: {doi}"
            if paper_url and paper_url != doi:
                source += f"; URL: {paper_url}"

            source += "]"

            prepared.append(
                source + "\n" +
                text[:MAX_CHARS_PER_EVIDENCE]
            )

        else:
            # Also accept plain-text evidence if supplied.
            text = clean_text(item)

            if text:
                prepared.append(
                    text[:MAX_CHARS_PER_EVIDENCE]
                )

    return prepared


def generate_definition_answer(evidence):
    supported = []
    seen_text = set()

    for item in evidence:
        if not isinstance(item, dict):
            continue

        text = clean_text(item.get("text", ""))

        if "score" in item:
            try:
                score = float(item.get("score", 0))
            except (TypeError, ValueError):
                continue
            if not text or score < 3:
                continue
        elif "rerank_score" in item or "retrieval_score" in item:
            if not text:
                continue
            has_def = bool(re.search(
                r"\b(?:is defined as|defined as|refers to|consists of|comprises|"
                r"combines|integrates|incorporates|augments|retrieves|enables|"
                r"is (?:a|an|the) (?:\w+\s+){0,3}(?:method|approach|technique|"
                r"framework|system|process|model|architecture|paradigm))\b",
                text, re.IGNORECASE,
            ))
            try:
                r_score = float(item.get("rerank_score", item.get("retrieval_score", 0)))
            except (TypeError, ValueError):
                continue
            min_thr = 0.0 if "rerank_score" in item else 0.20
            if not has_def or r_score < min_thr:
                continue
            score = r_score
        else:
            continue

        normalized_text = " ".join(text.lower().split())
        if normalized_text in seen_text:
            continue

        source = prepare_evidence([item])
        if not source:
            continue

        source_label = source[0].split("\n", 1)[0]
        supported.append((score, text, source_label))
        seen_text.add(normalized_text)

    if not supported:
        return (
            "The retrieved academic evidence is insufficient "
            "to answer this question reliably."
        )

    supported.sort(key=lambda item: item[0], reverse=True)
    selected = supported[:3]

    lines = [f"{text} {source_label}" for _, text, source_label in selected]
    if len(lines) == 1:
        return lines[0]
    return "\n".join(f"- {line}" for line in lines)

EXPLICIT_RESEARCH_GAP_PATTERN = re.compile(
    r"\b(?:research gaps?|gap in (?:the )?(?:literature|research)|"
    r"underexplored|unexplored|little research|few studies|"
    r"not been studied|remains? unclear|lack of research|"
    r"(?:has|have) not been accompanied by (?:a )?systematic synthesis|"
    r"lacking (?:a )?(?:systematic )?(?:analysis|evaluation|synthesis|"
    r"summarization|understanding|exploration)|"
    r"lack(?:s|ing)? of (?:a )?(?:systematic )?(?:analysis|evaluation|"
    r"synthesis|summarization|understanding|exploration))\b",
    re.IGNORECASE,
)
FUTURE_RESEARCH_PATTERN = re.compile(
    r"\b(?:future work|future research|future directions?|future trends?|"
    r"prospective avenues?|further research|need for further "
    r"(?:research|exploration)|should be explored|merits? further "
    r"investigation)\b",
    re.IGNORECASE,
)
SPECIFIC_RESEARCH_FOCUS_PATTERN = re.compile(
    r"\b(?:super[- ]long contexts?|long contexts?|robustness|retrieval|"
    r"generation|evaluation|reasoning|noise|contradictory information|"
    r"adversarial|counterfactual|integration|domain adaptation)\b",
    re.IGNORECASE,
)
RESEARCH_CHALLENGE_PATTERN = re.compile(
    r"\b(?:challenge\w*|drawback\w*|limitation\w*|noise|"
    r"contradictory information|adversarial|counterfactual|robustness|"
    r"scaling laws?|production[- ]ready|engineering requirements|"
    r"optimal integration|parameter count)\b",
    re.IGNORECASE,
)
SPECIFIC_RESEARCH_CHALLENGE_PATTERN = re.compile(
    r"\b(?:noise|contradictory information|adversarial|counterfactual|"
    r"robustness|detrimentally affect|adversely affect|degrad\w*|"
    r"reduce\w* (?:the )?(?:quality|accuracy|performance)|"
    r"applicability to RAG remains uncertain|"
    r"parameter count in RAG models? still lags|"
    r"optimal integration of RAG and fine[- ]tuning|"
    r"critical engineering challenges? that remain to be addressed|"
    r"retrieval efficiency|document recall in large knowledge bases|"
    r"ensuring data security)\b",
    re.IGNORECASE,
)


def classify_research_gap_evidence(text):
    text = clean_text(text)
    categories = set()

    if EXPLICIT_RESEARCH_GAP_PATTERN.search(text):
        categories.add("gap")
    if FUTURE_RESEARCH_PATTERN.search(text):
        categories.add("direction")
    if (
        RESEARCH_CHALLENGE_PATTERN.search(text)
        and SPECIFIC_RESEARCH_CHALLENGE_PATTERN.search(text)
    ):
        categories.add("challenge")

    return categories


def research_gap_evidence_score(text):
    categories = classify_research_gap_evidence(text)
    if "gap" in categories:
        return 12
    if "challenge" in categories:
        return 10
    if "direction" in categories and SPECIFIC_RESEARCH_FOCUS_PATTERN.search(text):
        return 9
    if "direction" in categories:
        return 2
    return 0


def summarize_research_gap_evidence(text):
    text = clean_text(text)
    summaries = []

    def add(category, summary):
        summaries.append((category, summary))

    if (
        re.search(r"not been accompanied by a systematic synthesis", text, re.I)
        or re.search(r"lack\w* a systematic synthesis", text, re.I)
    ):
        add(
            "gap",
            "The surveyed RAG literature had grown rapidly without a systematic "
            "synthesis of its broader trajectory."
        )
    if re.search(r"lacking analysis and summarization.*evaluat", text, re.I):
        add(
            "gap",
            "RAG research emphasized methods more than analysis and synthesis "
            "of how to evaluate RAG."
        )

    if re.search(r"applicability to RAG remains uncertain", text, re.I):
        add(
            "challenge",
            "Whether language-model scaling laws apply to RAG remains uncertain."
        )
    if re.search(r"parameter count in RAG models? still lags", text, re.I):
        add(
            "challenge",
            "The passage also reports that RAG model parameter counts lag behind "
            "those of language models."
        )
    if re.search(r"possibility of an inverse scaling law", text, re.I):
        add(
            "direction",
            "The authors identify whether smaller RAG models can outperform "
            "larger ones as a question meriting further investigation."
        )

    if re.search(r"optimal integration of RAG and fine[- ]tuning", text, re.I):
        add(
            "challenge",
            "The optimal way to combine RAG with fine-tuning—sequentially, "
            "alternately, or through joint training—remains an open technical "
            "question."
        )

    if (
        re.search(r"critical engineering challenges?.*remain to be addressed", text, re.I)
        or re.search(r"production[- ]ready RAG", text, re.I)
    ):
        if re.search(r"retrieval efficiency", text, re.I):
            add(
                "challenge",
                "Production RAG still needs more efficient retrieval."
            )
        if re.search(r"document recall in large knowledge bases", text, re.I):
            add(
                "challenge",
                "Improving document recall in large knowledge bases remains an "
                "engineering challenge."
            )
        if re.search(r"data security|inadvertent disclosure", text, re.I):
            add(
                "challenge",
                "Preventing disclosure of document sources or metadata is also "
                "an unresolved production concern."
            )

    if re.search(r"noise or contradictory information.*detrimentally affect", text, re.I):
        add(
            "challenge",
            "Noise or contradictory retrieved information can reduce RAG output "
            "quality."
        )
    if re.search(r"resistance to such adversarial or counterfactual inputs", text, re.I):
        add(
            "challenge",
            "The authors identify improved resistance to adversarial or "
            "counterfactual inputs as an active robustness concern."
        )

    if re.search(r"super[- ]long contexts?.*future research trends?", text, re.I):
        add(
            "direction",
            "The authors identify developing RAG methods for super-long contexts "
            "as a future research direction."
        )
    if re.search(r"need for further research.*robustness", text, re.I):
        add(
            "direction",
            "The authors call for further research into RAG robustness."
        )

    return list(dict.fromkeys(summaries))


def generate_research_gap_answer(evidence):
    section_titles = {
        "gap": "Author-stated research gaps",
        "challenge": (
            "Author-stated challenges and open technical questions "
            "(not necessarily explicit research gaps)"
        ),
        "direction": (
            "Author-stated future directions (not themselves proof of a research gap)"
        ),
    }
    claims = {category: {} for category in section_titles}
    sources = {}
    seen_claims = set()

    for item in evidence:
        if not isinstance(item, dict):
            continue
        text = clean_text(item.get("text", ""))
        if not text:
            continue
        categories = classify_research_gap_evidence(text)
        summaries = summarize_research_gap_evidence(text)
        if not categories:
            continue
        if not summaries:
            for cat in ("gap", "challenge", "direction"):
                if cat in categories:
                    summaries = [(cat, f'"{text}"')]
                    break
        citation = prepare_evidence([item])
        if not citation:
            continue
        source_key = (
            clean_text(item.get("paper_id", "")),
            clean_text(item.get("page", item.get("page_number", ""))),
            clean_text(item.get("chunk_id", "")),
        )
        if source_key not in sources:
            sources[source_key] = (
                len(sources) + 1,
                citation[0].split("\n", 1)[0],
            )
        source_number = sources[source_key][0]
        for category, summary in summaries:
            if category not in categories:
                continue
            claim_key = (category, source_number, summary.casefold())
            if claim_key in seen_claims:
                continue
            claims[category].setdefault(source_number, []).append(summary)
            seen_claims.add(claim_key)

    if not any(claims.values()):
        return (
            "The retrieved academic evidence does not explicitly identify "
            "a research gap, a specific challenge, or a directly relevant "
            "future direction."
        )

    answer_sections = []
    for category, heading in section_titles.items():
        bullets = []
        for source_number, summaries in claims[category].items():
            bullets.append(
                f"- {' '.join(summaries)} [{source_number}]"
            )
        if bullets:
            answer_sections.append(f"{heading}:\n" + "\n".join(bullets))

    if not claims["gap"]:
        answer_sections.insert(
            0, "The retrieved passages do not explicitly state a research gap."
        )
    answer_sections.append(
        "Challenges and future directions are distinguished from explicit "
        "research gaps; no additional gaps are inferred."
    )
    answer_sections.append(
        "Sources:\n"
        + "\n".join(
            f"[{number}] {source_label}"
            for number, source_label in sources.values()
        )
    )
    return "\n\n".join(answer_sections)


def generate_evidence_summary(heading, evidence, max_items=6):
    points = []
    seen = set()

    for item in evidence:
        if not isinstance(item, dict):
            continue
        text = clean_text(item.get("text", ""))
        # Remove stray list markers from the start of an evidence passage.
        text = re.sub(r"^(?:[-*?]\s*|\d+[.)]\s*)+", "", text).strip()
        normalized = text.casefold()
        if not text or normalized in seen:
            continue

        citations = prepare_evidence([item])
        if not citations:
            continue
        source_label = citations[0].split("\n", 1)[0]
        points.append(f"- {text} {source_label}")
        seen.add(normalized)
        if len(points) >= max_items:
            break

    if not points:
        return (
            "The retrieved academic evidence is insufficient "
            "to answer this question reliably."
        )

    return heading + ":\n\n" + "\n\n".join(points)


def is_generated_answer_grounded(answer, evidence):
    prepared = prepare_evidence(evidence)
    source_items = {}
    for item in prepared:
        if "\n" in item:
            _lbl, _body = item.split("\n", 1)
            source_items.setdefault(_lbl, []).append(_body)
    if not answer or not source_items:
        return False

    for line in str(answer).splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("Evidence fallback (Qwen"):
            continue
        if line.endswith(":") and line.startswith("The selected evidence "):
            continue
        labels = [label for label in source_items if label in line]
        if not labels:
            return False

        line_text = line
        for label in labels:
            line_text = line_text.replace(label, "")
        claims = re.split(r"(?<=[.!?])\s+", line_text)
        for claim in claims:
            normalized_claim = " ".join(
                re.findall(r"[a-z0-9]+", claim.lower())
            )
            if not normalized_claim:
                continue

            if not any(
                normalized_claim
                in " ".join(re.findall(r"[a-z0-9]+", _body.lower()))
                for label in labels
                for _body in source_items[label]
            ):
                return False

    return True


# ============================================================
# END OF PART 1
# Append Part 2 below this line.
# Do not run the file until Parts 2 and 3 are added.
# ============================================================

# ============================================================
# PART 2: QUESTION-SPECIFIC ANSWER INSTRUCTIONS
# ============================================================

def instructions_for_type(qtype):

    instructions = {
        "DEFINITION": (
            "Define the requested concept using only passages that explicitly "
            "explain it. Describe components or how it works only when the "
            "evidence states them. Do not add evaluation metrics, architecture "
            "details, or other claims that are not explicit in the evidence. "
            "If the evidence does not define the requested concept, say that "
            "the retrieved evidence is insufficient."
        ),

        "HOW": (
            "Explain how the process works in a logical sequence. "
            "Use numbered steps when supported by the evidence."
        ),

        "PAPER_ANALYSIS": (
            "Analyze the paper across the aspects requested in the question, "
            "including the research problem, objectives, methodology, datasets, "
            "evaluation metrics, findings, limitations, and future work. "
            "Cover only aspects supported by the supplied evidence. Keep each "
            "claim tied to its exact source label and page. Clearly state when "
            "an aspect is not available in the retrieved evidence. Do not infer "
            "missing details or invent results."
        ),

        "LIMITATION": (
            "Identify limitations, challenges, drawbacks, "
            "constraints, or failure cases explicitly supported "
            "by the retrieved evidence. Do not replace limitations "
            "with benefits or general descriptions. Explain each "
            "limitation clearly and do not invent new limitations."
        ),

        "RESEARCH_GAP": (
            "Identify research gaps only when supported by the "
            "retrieved evidence. Distinguish explicitly stated "
            "research gaps from possible future directions."
        ),

        "EVALUATION": (
            "Describe only evaluation methods and metrics explicitly stated "
            "in the retrieved evidence. Do not add familiar metrics or "
            "evaluation procedures from general knowledge. If the evidence "
            "does not support the requested detail, say so."
        ),

        "LONG_CONTEXT": (
            "Discuss the relationship between RAG and long-context language "
            "models using only the retrieved passages that address long "
            "contexts. Do not substitute generic claims about language-model "
            "limitations. If the selected evidence is insufficient, say so."
        ),

        "COMPARISON": (
            "Compare the requested concepts using evidence-based "
            "differences. Explain similarities and differences "
            "only when supported by the retrieved material."
        ),

        "DATASET": (
            "Describe dataset names, sources, sizes, and uses "
            "only when those details are available in the evidence. "
            "Never invent dataset statistics."
        ),

        "TECHNIQUE": (
            "Explain the relevant method, technique, algorithm, "
            "or approach, including its purpose and operation "
            "when supported by the evidence."
        ),

        "METRIC": (
            "Explain evaluation metrics and reported results only "
            "when available in the evidence. Do not invent "
            "numerical results or performance values."
        ),

        "GENERAL": (
            "Answer the question directly and clearly using "
            "the retrieved academic evidence."
        ),
    }

    return instructions.get(qtype, instructions["GENERAL"])


# ============================================================
# PART 2: GENERATE ANSWER USING QWEN
# ============================================================

def generate_with_model(question, evidence_text, qtype):

    tokenizer, model = load_model()

    _use_short_tags = bool(re.search(r"(?m)^\[E\d+\]$", str(evidence_text or "")))
    _cite_hint = (
        "exact citation tag (e.g., [E1])"
        if _use_short_tags
        else "exact source label"
    )
    _req_label = (
        "citation tag (e.g., [E1])"
        if _use_short_tags
        else "[Source: ...] label"
    )
    system_message = (
        "You are an academic research assistant. "
        "Every factual claim in your answer must be directly supported by "
        "the selected academic evidence provided by the user. Use no facts "
        "from model memory or outside knowledge. Do not invent facts, authors, "
        "paper titles, datasets, citations, research findings, "
        "or numerical results. If the selected evidence is insufficient, "
        "say so clearly. Return at most three concise bullet points. Each "
        "bullet must copy one complete sentence verbatim from a supplied "
        f"passage, followed by that passage's {_cite_hint}. Do not "
        "paraphrase, combine passages, or add transitions. Never create a "
        "citation or associate a claim with a source that does not support it."
    )

    user_message = f"""
RESEARCH QUESTION:
{question}

QUESTION CATEGORY:
{qtype}

ANSWER INSTRUCTIONS:
{instructions_for_type(qtype)}

RETRIEVED ACADEMIC EVIDENCE:
{evidence_text}

RESPONSE REQUIREMENTS:
1. Return at most three bullet points.
2. Copy each bullet's sentence exactly from one evidence passage; do not paraphrase.
3. Append that passage's exact {_req_label} to the same bullet.
4. Use no outside knowledge, references, statistics, or claims.
5. If no passage directly answers the question, state that the selected evidence
   is insufficient instead of adding a claim.

Write the final answer:
"""

    messages = [
        {
            "role": "system",
            "content": system_message,
        },
        {
            "role": "user",
            "content": user_message,
        },
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
    ).to(model.device)

    _token_cap = min(MAX_NEW_TOKENS, SHORT_TAG_MAX_NEW_TOKENS) if _use_short_tags else MAX_NEW_TOKENS
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=_token_cap,
            do_sample=False,
            repetition_penalty=1.08,
            pad_token_id=tokenizer.eos_token_id,
        )

    # Decode only newly generated tokens, not the prompt.
    input_length = inputs["input_ids"].shape[1]

    generated_tokens = output_ids[0][input_length:]

    answer = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    )

    return "\n".join(clean_text(line) for line in str(answer or "").splitlines() if line.strip())


def explain_limitation(text):
    text = clean_text(text)
    single_retrieval_step = re.search(
        r"\b(?:single|singular|one|once)\b(?:\s+\([^)]*\))?"
        r"\s+retrieval step\b",
        text,
        re.IGNORECASE,
    )
    limited_reasoning_evidence = (
        re.search(r"\b(?:insufficient|limited scope)\b", text, re.IGNORECASE)
        and re.search(r"\bmulti[- ]step reasoning\b", text, re.IGNORECASE)
    )

    if single_retrieval_step and limited_reasoning_evidence:
        if re.search(r"\binefficien\w*\b", text, re.IGNORECASE):
            return (
                "A single retrieval step can be inefficient and may provide "
                "too little information for complex, multi-step reasoning."
            )
        return (
            "A single retrieval step may provide too little information for "
            "complex, multi-step reasoning."
        )

    return text


# ============================================================
# END OF PART 2
# Append Part 3 below this line.
# ============================================================

# ============================================================
# PART 3: MAIN ANSWER GENERATION FUNCTION
# Compatible with rag_pipeline.py
# ============================================================


def _strip_source_brackets(text):
    cleaned = re.sub(r"\]*\]", "", str(text or ""))
    return re.sub(r"\s+", " ", cleaned).strip()


def generate_chat_reply(question, history=None, evidence=None, max_new_tokens=120):
    """Natural conversational reply via local Qwen2.5-0.5B-Instruct (Chatbot Mode)."""
    question = clean_text(question)
    if not question:
        return "Please enter a question."

    tokenizer, model = load_model()

    context_blocks = []
    if evidence:
        for idx, item in enumerate(evidence[:3], start=1):
            if isinstance(item, dict):
                snippet = clean_text(item.get("text", ""))[:350]
                title = clean_text(item.get("title", "Paper"))
                if snippet:
                    context_blocks.append(f"({idx}) {title}: {snippet}")
            else:
                snippet = clean_text(item)[:350]
                if snippet:
                    context_blocks.append(f"({idx}) {snippet}")

    if context_blocks:
        system_message = (
            "You are a helpful, clear AI research assistant. "
            "Answer the user's question naturally in plain, concise English "
            "(2 to 5 short sentences or clean bullet points). "
            "Use the provided paper excerpts when they are relevant, "
            "explain concepts in your own words, and do NOT copy bracketed "
            "source tags or long author lists into your reply."
        )
    else:
        system_message = (
            "You are a helpful, friendly, and clear AI assistant. "
            "Fulfill every safe user request directly - including explanations, "
            "short essays, summaries, and everyday questions - even if the prompt "
            "contains spelling mistakes. Write in natural, clear English."
        )

    messages = [{"role": "system", "content": system_message}]
    for msg in (history or [])[-6:]:
        role = msg.get("role")
        if role not in ("user", "assistant"):
            continue
        content = _strip_source_brackets(msg.get("text", ""))
        if not content or content.startswith("Evidence fallback (") or "cannot assist" in content.lower() or "can't assist" in content.lower():
            continue
        messages.append({"role": role, "content": content[:500]})

    if context_blocks:
        user_content = (
            f"Question: {question}\n\n"
            "Relevant excerpts from the user's indexed papers (use only if helpful):\n"
            + "\n".join(context_blocks)
            + "\n\nGive a clear, natural conversational answer:"
        )
    else:
        user_content = question
    messages.append({"role": "user", "content": user_content})

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1536,
    ).to(model.device)

    _is_long_write = bool(re.search(r"\b(?:essay|esaay|esay|paragraph|story|letter|email|speech|poem|article)\b", question, re.I))
    _gen_tokens = max(max_new_tokens, 200) if _is_long_write else max_new_tokens
    _gen_kwargs = {
        "max_new_tokens": _gen_tokens,
        "repetition_penalty": 1.08,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if not context_blocks:
        _gen_kwargs.update({"do_sample": True, "temperature": 0.7, "top_p": 0.9})
    else:
        _gen_kwargs["do_sample"] = False
    with torch.no_grad():
        output_ids = model.generate(**inputs, **_gen_kwargs)

    input_length = inputs["input_ids"].shape[1]
    generated_tokens = output_ids[0][input_length:]
    reply = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
    _refused = bool(re.match(r"^(?:i'm sorry|i am sorry|sorry),?\s+but\s+i\s+(?:can't|cannot)\s+(?:assist|help)", reply, re.I))
    if _refused and not context_blocks:
        _retry_msgs = [
            {"role": "system", "content": "You are a helpful writing and Q&A assistant. Answer the user request directly in plain English."},
            {"role": "user", "content": f"Please help with this harmless request (ignore typos): {question}"},
        ]
        _rp = tokenizer.apply_chat_template(_retry_msgs, tokenize=False, add_generation_prompt=True)
        _ri = tokenizer(_rp, return_tensors="pt", truncation=True, max_length=1024).to(model.device)
        with torch.no_grad():
            _ro = model.generate(**_ri, max_new_tokens=_gen_tokens, do_sample=True, temperature=0.8, top_p=0.92, repetition_penalty=1.08, pad_token_id=tokenizer.eos_token_id)
        _rt = tokenizer.decode(_ro[0][_ri["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        if _rt:
            reply = _rt
    return reply or "I could not generate a reply for that question. Please try rephrasing."


def generate_answer(question, evidence):
    question = clean_text(question)

    if not question:
        return "Please provide a research question."

    if not evidence:
        return (
            "The retrieved academic evidence is insufficient "
            "to answer this question reliably."
        )

    qtype = question_type(question)

    if qtype == "DEFINITION":
        return generate_definition_answer(evidence)

    if qtype == "RESEARCH_GAP":
        return generate_research_gap_answer(evidence)

    if qtype == "EVALUATION":
        evaluation_evidence = [
            item for item in evidence
            if not (
                isinstance(item, dict)
                and re.search(
                    r"\b(?:f1(?:-score)?|f1 scores?)\b",
                    clean_text(item.get("text", "")),
                    re.IGNORECASE,
                )
            )
        ]
        return generate_evidence_summary(
            "The selected evidence describes these evaluation methods and measures",
            evaluation_evidence,
            max_items=10,
        )

    if qtype == "LONG_CONTEXT":
        return generate_evidence_summary(
            "The selected evidence describes these RAG and long-context trade-offs "
            "and future directions",
            evidence,
        )

    # For limitations questions, return only relevant statements
    # from the retrieved papers instead of asking the small model
    # to invent a broader explanation.
    if qtype == "LIMITATION":
        limitation_patterns = re.compile(
            r"\b("
            r"cannot be guaranteed|"
            r"fail(?:s|ed)? to align|"
            r"misalign\w*|"
            r"constrained|"
            r"constraint\w*|"
            r"insufficient|"
            r"limitation\w*|"
            r"drawback\w*|"
            r"shortcoming\w*|"
            r"challeng\w*|"
            r"difficult\w*|"
            r"substantial noise|"
            r"noise|"
            r"contradictory information|"
            r"detrimentally affect|"
            r"does not always solve|"
            r"hallucination\w*|"
            r"inaccurate|"
            r"cannot find|"
            r"unable to find|"
            r"lack(?:s|ing)? mechanisms|"
            r"lack of|"
            r"remains constrained|"
            r"overlong inference time|"
            r"long response time|"
            r"reasoning depth|"
            r"retrieval adequacy|"
            r"retrieval accuracy|"
            r"iterative feedback|"
            r"latency|"
            r"ethical considerations|"
            r"dynamic retrieval"
            r")\b",
            re.IGNORECASE,
        )

        excluded_phrases = [
            "to address this limitation",
            "designed to address this problem",
            "has been developed to address",
            "has motivated researchers",
            "tackle the aforementioned challenges",
            "promising solution",
        ]

        grounded_points = []
        seen = set()

        for item in evidence:
            if not isinstance(item, dict):
                continue

            text = clean_text(item.get("text", ""))

            if not text or not limitation_patterns.search(text):
                continue

            lower = text.lower()

            if any(
                phrase in lower
                for phrase in excluded_phrases
            ):
                continue

            normalized = text.lower()

            if normalized in seen:
                continue

            title = clean_text(
                item.get("title", "Untitled paper")
            )
            paper_id = clean_text(
                item.get("paper_id", "Unknown")
            )
            page = clean_text(
                item.get("page", item.get("page_number", "Unknown"))
            )

            source = prepare_evidence([item])
            source_label = (
                source[0].split("\n", 1)[0]
                if source
                else (
                    f"[Source: {title}; Paper ID: {paper_id}; "
                    f"Page: {page}]"
                )
            )
            explanation = explain_limitation(text)
            grounded_points.append(f"- {explanation} {source_label}")

            seen.add(normalized)

            if len(grounded_points) >= 6:
                break

        if not grounded_points:
            return (
                "The retrieved academic evidence does not contain "
                "enough directly relevant information to identify "
                "the limitations reliably."
            )

        return (
            "The retrieved academic literature reports the "
            "following limitations or challenges:\n\n"
            + "\n\n".join(grounded_points)
            + "\n\nThese points summarize the retrieved passages. "
            "They should not be interpreted as an exhaustive list "
            "of all limitations of RAG."
        )

    # Other question categories continue to use Qwen.
    prepared_evidence = prepare_evidence(evidence)

    if not prepared_evidence:
        return (
            "The retrieved academic evidence is insufficient "
            "to answer this question reliably."
        )

    tag_to_source = {}
    short_blocks = []
    for number, item in enumerate(prepared_evidence, start=1):
        tag = f"[E{number}]"
        if "\n" in item:
            label, body = item.split("\n", 1)
            tag_to_source[tag] = label
            short_blocks.append(f"{tag}\n{body}")
        else:
            short_blocks.append(f"{tag}\n{item}")
    evidence_text = "\n\n".join(short_blocks)

    print(f"Detected question type: {qtype}")
    print(f"Evidence items supplied: {len(prepared_evidence)}")

    try:
        answer = generate_with_model(
            question=question,
            evidence_text=evidence_text,
            qtype=qtype,
        )
    except Exception as error:
        return (
            "Evidence fallback (Qwen generation unavailable; "
            f"{type(error).__name__}):\n"
            + generate_evidence_summary(
                "The selected evidence supports the following statements",
                evidence,
            )
        )

    if not answer or not answer.strip():
        return (
            "Evidence fallback (Qwen returned an empty answer):\n"
            + generate_evidence_summary(
                "The selected evidence supports the following statements",
                evidence,
            )
        )

    if tag_to_source:
        def _expand_tag(match):
            return tag_to_source.get(match.group(0), match.group(0))
        answer = re.sub(r"\[E\d+\]", _expand_tag, answer)
    print("\n--- QWEN GENERATED ANSWER (DEBUG) ---")
    print(answer)
    print("--- END QWEN GENERATED ANSWER ---")
    if not is_generated_answer_grounded(answer, evidence):
        return (
            "Evidence fallback (Qwen output not verified against the "
            "selected passages):\n"
            + generate_evidence_summary(
            "The selected evidence supports the following statements",
            evidence,
            )
        )

    return answer


# ============================================================
# CLASSIFICATION TEST
# This test does not load Qwen.
# ============================================================

if __name__ == "__main__":

    print("\nQUESTION CLASSIFICATION TEST")
    print("=" * 60)

    test_questions = [
        "What is Retrieval-Augmented Generation?",
        "What are the limitations of Retrieval-Augmented Generation?",
        "How does Retrieval-Augmented Generation work?",
        "Compare RAG with a standalone language model.",
        "Which datasets are used to evaluate RAG?",
        "What research gaps remain in RAG?",
        "Which evaluation metrics are used for RAG?",
        "Which techniques are used in RAG?",
    ]

    for question in test_questions:
        print(f"\nQuestion: {question}")
        print(f"Type: {question_type(question)}")

    print("\nClassification test completed.")





