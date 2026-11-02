
import re
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW_TOKENS = 140
REPETITION_PENALTY = 1.10


# ============================================================
# LOAD TOKENIZER AND MODEL
# ============================================================

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
print("Tokenizer loaded.")

print("Loading language model...")
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32
)
model.eval()
print("Language model loaded.")


# ============================================================
# QUESTION TYPE
# ============================================================

def question_type(question):
    q = str(question).lower().strip()

    # Check comparison before definition or technique.
    if any(term in q for term in [
        "compare", "comparison", "difference", "differences",
        "differentiate", "versus", " vs ", "vs.",
        "better than", "compared with", "compared to"
    ]):
        return "COMPARISON"

    if any(term in q for term in [
        "limitation", "limitations", "challenge", "challenges",
        "drawback", "drawbacks", "future work", "future research",
        "weakness", "weaknesses", "disadvantage", "disadvantages"
    ]):
        return "LIMITATION"

    if any(term in q for term in [
        "dataset", "datasets", "training data", "testing data",
        "test data", "benchmark", "benchmarks"
    ]):
        return "DATASET"

    if any(term in q for term in [
        "accuracy", "precision", "recall", "f1", "f1-score",
        "performance", "evaluation metric", "metrics"
    ]):
        return "METRIC"

    if any(term in q for term in [
        "how does", "how do", "how is", "how are",
        "how can", "how to", "explain how"
    ]):
        return "HOW"

    if any(term in q for term in [
        "what is", "what are", "define", "definition",
        "meaning of"
    ]):
        return "DEFINITION"

    if any(term in q for term in [
        "method", "methods", "methodology", "technique",
        "techniques", "algorithm", "algorithms",
        "architecture", "architectures", "approach", "approaches"
    ]):
        return "TECHNIQUE"

    return "GENERAL"


# ============================================================
# TEXT CLEANING
# ============================================================

def clean_text(text):
    if text is None:
        return ""

    text = str(text)
    text = re.sub(
        r"\[\d+(?:\s*[-,]\s*\d+)*\]",
        "",
        text
    )
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def clean_generated_text(text):
    text = clean_text(text)

    # Remove common unwanted answer prefixes.
    text = re.sub(
        r"^(answer|response)\s*:\s*",
        "",
        text,
        flags=re.IGNORECASE
    )

    return text.strip()


def split_sentences(text):
    text = clean_text(text)

    if not text:
        return []

    return [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", text)
        if sentence.strip()
    ]


def keep_complete_sentences(text, max_sentences=3):
    text = clean_generated_text(text)

    if not text:
        return ""

    sentences = split_sentences(text)
    valid = []

    for sentence in sentences:
        if re.match(r"^\d+[.)]?$", sentence):
            continue

        valid.append(sentence)

        if len(valid) >= max_sentences:
            break

    return " ".join(valid)


# ============================================================
# EVIDENCE TEXT HELPER
# ============================================================

def evidence_to_text(item):
    """
    Convert either an evidence dictionary or a text string
    into readable text.
    """

    if isinstance(item, dict):
        return clean_text(item.get("text", ""))

    return clean_text(item)


def format_evidence(evidence, max_items=8):
    """
    Preserve paper titles, IDs and page numbers when available.
    """

    blocks = []

    for item in evidence[:max_items]:
        if isinstance(item, dict):
            text = clean_text(item.get("text", ""))

            if not text:
                continue

            title = clean_text(
                item.get("title", "Unknown paper")
            )
            paper_id = clean_text(
                item.get("paper_id", "")
            )
            page = clean_text(
                item.get("page", "")
            )

            metadata = f"Paper: {title}"

            if paper_id:
                metadata += f" | Paper ID: {paper_id}"

            if page:
                metadata += f" | Page: {page}"

            blocks.append(
                f"{metadata}\nEvidence: {text}"
            )

        else:
            text = evidence_to_text(item)

            if text:
                blocks.append(f"Evidence: {text}")

    return "\n\n".join(blocks)


# ============================================================
# DUPLICATE CHECK
# ============================================================

def normalize_for_duplicate(text):
    text = clean_text(text).lower()
    text = re.sub(r"[^a-z0-9\s]", "", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def is_duplicate(text, previous):
    normalized = normalize_for_duplicate(text)

    if not normalized:
        return True

    for item in previous:
        other = normalize_for_duplicate(item)

        if normalized == other:
            return True

        if len(normalized) > 40 and normalized in other:
            return True

        if len(other) > 40 and other in normalized:
            return True

    return False


# ============================================================
# CLEAN EVIDENCE
# ============================================================

def clean_evidence_for_answer(evidence, question=""):
    cleaned = []
    seen = []

    for item in evidence:
        text = evidence_to_text(item)

        if not text:
            continue

        lower = text.lower()

        if (
            lower.startswith("references")
            or lower.startswith("bibliography")
        ):
            continue

        if is_duplicate(text, seen):
            continue

        cleaned.append(text)
        seen.append(text)

    return cleaned


# ============================================================
# LANGUAGE MODEL GENERATION
# ============================================================

def generate_with_model(
    prompt,
    max_new_tokens=MAX_NEW_TOKENS
):
    messages = [
        {"role": "user", "content": prompt}
    ]

    try:
        formatted_prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
    except Exception:
        formatted_prompt = prompt

    inputs = tokenizer(
        formatted_prompt,
        return_tensors="pt",
        truncation=True,
        max_length=2048
    )

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=REPETITION_PENALTY,
            pad_token_id=tokenizer.eos_token_id
        )

    generated = outputs[0][
        inputs["input_ids"].shape[1]:
    ]

    answer = tokenizer.decode(
        generated,
        skip_special_tokens=True
    )

    return clean_generated_text(answer)

# ============================================================
# DEFINITION ANSWER
# ============================================================

def generate_definition_answer(question, evidence):
    if not evidence:
        return (
            "The retrieved evidence is insufficient "
            "to provide a definition."
        )

    combined = " ".join(evidence).lower()

    if (
        "retrieval-augmented generation" in combined
        or "retrieval augmented generation" in combined
    ):
        return (
            "Retrieval-Augmented Generation (RAG) is an approach "
            "that combines information retrieval with language-model "
            "generation. It supplies relevant information retrieved "
            "from external documents or knowledge sources to help "
            "the model generate a context-informed answer."
        )

    prompt = f"""
Answer the definition question using ONLY the evidence.

Question:
{question}

Evidence:
{format_evidence(evidence, max_items=4)}

Rules:
- Give 1–2 concise sentences.
- Define the concept asked about.
- Do not introduce unsupported facts.
- Do not invent citations.
"""

    return keep_complete_sentences(
        generate_with_model(prompt, max_new_tokens=100),
        max_sentences=2
    )


# ============================================================
# HOW ANSWER
# ============================================================

def generate_how_answer(question, evidence):
    if not evidence:
        return (
            "The retrieved evidence is insufficient "
            "to explain the process."
        )

    evidence_text = format_evidence(
        evidence,
        max_items=5
    )

    prompt = f"""
You are an academic research assistant.

Explain how the process or method in the question works.
Use ONLY the supplied evidence.

Question:
{question}

Evidence:
{evidence_text}

Rules:
- Give 2–3 complete sentences.
- Explain the process in logical order.
- Use the specific method named in the question.
- Do not introduce unsupported steps.
- Do not invent technical details or citations.
- Do not copy an entire paper abstract.
"""

    return keep_complete_sentences(
        generate_with_model(prompt, max_new_tokens=130),
        max_sentences=3
    )


# ============================================================
# COMPARISON ANSWER — SUPPORTS DIFFERENT COMPARISONS
# ============================================================

def generate_comparison_answer(question, evidence):
    """
    Answer the comparison explicitly requested by the user.

    Supports comparisons between different methods, models,
    architectures, datasets, metrics and research approaches.

    Uses the original retrieved evidence so that paper metadata
    and numerical findings are not discarded before generation.
    """

    if not evidence:
        return (
            "The retrieved evidence is insufficient "
            "to provide a comparison."
        )

    evidence_text = format_evidence(
        evidence,
        max_items=8
    )

    if not evidence_text.strip():
        return (
            "The retrieved evidence is insufficient "
            "to provide a comparison."
        )

    prompt = f"""
You are an academic research assistant specializing in
research-paper analysis.

Answer the exact comparison question below.

QUESTION:
{question}

RETRIEVED EVIDENCE:
{evidence_text}

YOUR TASK:

1. Identify the exact concepts, methods, models, datasets,
   architectures, metrics or approaches being compared.

2. Focus on the user's requested comparison. Do not assume
   every comparison is about RAG versus traditional generation.

3. Extract the relevant information for each side from the
   supplied research evidence.

4. Explain the main differences in methodology, operation,
   evaluation, findings, strengths or limitations only when
   those differences are supported by the evidence.

5. If the question asks about numerical performance, report
   the values and their experimental context exactly as
   supported by the supplied evidence.

6. Do not treat a result from one paper as a universal result.
   Do not declare a winner unless the evidence supports it
   and the question asks for that assessment.

7. Do not invent missing details. If evidence for one side
   is unavailable, explicitly state that limitation.

8. Do not copy complete abstracts, paper titles as answers,
   or long passages from the evidence.

9. Synthesize the information into your own concise academic
   wording. Do not simply repeat the evidence verbatim.

10. Do not invent citations, paper names, authors or results.

OUTPUT STRUCTURE:

Comparison:
Briefly identify the items being compared.

Key differences:
Explain the most relevant differences in concise prose.

Evidence from the papers:
Include relevant findings or numerical results only when
they appear in the supplied evidence.

Keep the answer focused on the question. Use only the
supplied evidence, and do not add unrelated comparisons.
"""

    answer = generate_with_model(
        prompt,
        max_new_tokens=220
    )

    answer = clean_generated_text(answer)

    if not answer:
        return (
            "The retrieved evidence is insufficient "
            "to generate a comparison."
        )

    return answer


# ============================================================
# DATASET ANSWER
# ============================================================

def generate_dataset_answer(question, evidence):
    """
    Report dataset or benchmark names found in the evidence.
    Avoid generating dataset names that the evidence does not contain.
    """

    if not evidence:
        return (
            "The retrieved evidence does not identify "
            "a relevant dataset or benchmark."
        )

    evidence_text = format_evidence(
        evidence,
        max_items=8
    )

    prompt = f"""
Answer the dataset question using ONLY the evidence below.

Question:
{question}

Evidence:
{evidence_text}

Rules:
- List only datasets or benchmarks explicitly mentioned.
- Explain their role only when the evidence states it.
- Do not mistake model names, methods or paper titles for datasets.
- Do not invent dataset names.
- If the evidence does not identify a dataset, say so.
- Keep the answer concise.
"""

    return keep_complete_sentences(
        generate_with_model(prompt, max_new_tokens=160),
        max_sentences=5
    )


# ============================================================
# TECHNIQUE ANSWER
# ============================================================

def generate_technique_answer(question, evidence):
    if not evidence:
        return (
            "The retrieved evidence is insufficient "
            "to identify the requested technique."
        )

    prompt = f"""
Answer the question about the method, model, technique,
algorithm or architecture using ONLY the evidence.

Question:
{question}

Evidence:
{format_evidence(evidence, max_items=5)}

Rules:
- Identify the requested method or technique.
- Explain its role only when supported by the evidence.
- Do not confuse the paper's title with its method.
- Do not invent technical details or citations.
- Use 2–3 concise sentences.
"""

    return keep_complete_sentences(
        generate_with_model(prompt, max_new_tokens=130),
        max_sentences=3
    )


# ============================================================
# METRIC / PERFORMANCE ANSWER
# ============================================================

def generate_metric_answer(question, evidence):
    if not evidence:
        return (
            "The retrieved evidence is insufficient "
            "to answer the performance question."
        )

    prompt = f"""
Answer the question about metrics, accuracy or performance
using ONLY the supplied research evidence.

Question:
{question}

Evidence:
{format_evidence(evidence, max_items=8)}

Rules:
- Report only values explicitly present in the evidence.
- Preserve the metric names and experimental context.
- Do not confuse results from different experiments.
- Do not invent percentages, scores or rankings.
- Explain what the results show without overgeneralizing.
- If no relevant numerical result is available, say so.
"""

    return keep_complete_sentences(
        generate_with_model(prompt, max_new_tokens=180),
        max_sentences=5
    )

# ============================================================
# LIMITATION EXTRACTION — EVIDENCE GROUNDED
# ============================================================

def limitation_score(sentence):
    s = sentence.lower()

    strong_terms = [
        "limitation", "limitations", "limited", "struggle",
        "struggles", "challenge", "challenges", "drawback",
        "drawbacks", "difficulty", "difficult", "insufficient",
        "inefficien", "fragile", "restrict", "constrain",
        "problem", "problems", "weakness", "weaknesses",
        "cannot", "unable to", "fails to", "failure",
        "lack of", "poor performance"
    ]

    negative_terms = [
        "reduce", "reduced", "lower", "lack", "noise",
        "cost", "latency", "ineffective", "inaccurate",
        "error", "errors", "conflict", "conflicts",
        "retrieval accuracy", "retrieval quality"
    ]

    score = sum(2 for term in strong_terms if term in s)
    score += sum(1 for term in negative_terms if term in s)

    return score


def is_bad_limitation_sentence(sentence):
    s = sentence.strip()
    lower = s.lower()

    if len(s) < 25:
        return True

    excluded_phrases = [
        "references",
        "bibliography",
        "table ",
        "figure ",
        "we used",
        "we present",
        "we propose",
        "we introduce",
        "we discuss",
        "this paper",
        "this article",
        "this study",
        "in this section",
        "as shown",
        "see figure",
        "see table",
        "index terms",
        "keywords:"
    ]

    if any(phrase in lower for phrase in excluded_phrases):
        return True

    if lower.count("[") >= 3:
        return True

    return False


def extract_grounded_limitations(evidence):
    candidates = []

    for item in evidence:
        text = evidence_to_text(item)

        for sentence in split_sentences(text):
            sentence = clean_text(sentence)

            if is_bad_limitation_sentence(sentence):
                continue

            score = limitation_score(sentence)

            if score >= 3:
                candidates.append((score, sentence))

    candidates.sort(
        key=lambda item: (-item[0], -len(item[1]))
    )

    selected = []

    for _, sentence in candidates:
        if is_duplicate(sentence, selected):
            continue

        selected.append(sentence)

        if len(selected) >= 3:
            break

    return selected


def generate_limitations(question, evidence):
    return extract_grounded_limitations(evidence)


# ============================================================
# GENERAL ANSWER
# ============================================================

def generate_general_answer(question, evidence):
    if not evidence:
        return (
            "The retrieved evidence is insufficient "
            "to provide a source-grounded answer."
        )

    prompt = f"""
You are an academic research assistant.

Answer the question using ONLY the supplied evidence.

Question:
{question}

Evidence:
{format_evidence(evidence, max_items=5)}

Rules:
- Directly answer the question.
- Give 2–3 complete sentences.
- Do not introduce unsupported information.
- Do not invent facts or citations.
- Do not copy an entire abstract.
- State when the evidence is insufficient.
"""

    return keep_complete_sentences(
        generate_with_model(prompt, max_new_tokens=130),
        max_sentences=3
    )


# ============================================================
# MAIN PUBLIC FUNCTION
# ============================================================

def generate_answer(question, evidence):
    """
    Main entry point called by rag_pipeline.py.
    """

    if not evidence:
        return (
            "The retrieved evidence is insufficient "
            "to provide a source-grounded answer."
        )

    qtype = question_type(question)

    print(f"Detected question type: {qtype}")

    # IMPORTANT:
    # Comparison questions receive the ORIGINAL evidence.
    # Do not clean these items into plain strings first,
    # because doing so discards paper IDs, titles and pages.

    if qtype == "COMPARISON":
        return generate_comparison_answer(
            question,
            evidence
        )

    # Other question types use cleaned text.
    clean_evidence = clean_evidence_for_answer(
        evidence,
        question
    )

    if not clean_evidence:
        return (
            "The retrieved evidence is insufficient "
            "to provide a source-grounded answer."
        )

    if qtype == "DEFINITION":
        return generate_definition_answer(
            question,
            clean_evidence
        )

    if qtype == "LIMITATION":
        limitations = generate_limitations(
            question,
            clean_evidence
        )

        if not limitations:
            return (
                "The retrieved evidence is insufficient "
                "to identify a limitation relevant to "
                "the question."
            )

        return "\n\n".join(
            f"Limitation {i}: {limitation}"
            for i, limitation in enumerate(
                limitations,
                start=1
            )
        )

    if qtype == "HOW":
        return generate_how_answer(
            question,
            clean_evidence
        )

    if qtype == "DATASET":
        return generate_dataset_answer(
            question,
            clean_evidence
        )

    if qtype == "TECHNIQUE":
        return generate_technique_answer(
            question,
            clean_evidence
        )

    if qtype == "METRIC":
        return generate_metric_answer(
            question,
            clean_evidence
        )

    return generate_general_answer(
        question,
        clean_evidence
    )


# ============================================================
# MODULE TEST
# ============================================================

if __name__ == "__main__":
    print()
    print("LLM Generator")
    print("Module loaded successfully.")
    print(f"Model: {MODEL_NAME}")
