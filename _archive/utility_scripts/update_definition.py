
from pathlib import Path
import re

path = Path("src/llm_generator.py")
source = path.read_text(encoding="utf-8")

replacement = '''def generate_definition_answer(evidence):
    supported = []
    seen_text = set()

    for item in evidence:
        if not isinstance(item, dict):
            continue

        text = clean_text(item.get("text", ""))

        try:
            score = float(item.get("score", 0))
        except (TypeError, ValueError):
            continue

        if not text or score < 3:
            continue

        normalized_text = " ".join(text.lower().split())
        if normalized_text in seen_text:
            continue

        source = prepare_evidence([item])
        if not source:
            continue

        source_label = source[0].split("\\\\n", 1)[0]
        supported.append((score, text, source_label))
        seen_text.add(normalized_text)

    if not supported:
        return (
            "The retrieved academic evidence is insufficient "
            "to answer this question reliably."
        )

    supported.sort(key=lambda item: item[0], reverse=True)
    selected = supported[:3]

    return " ".join(
        f"{text} {source_label}"
        for _, text, source_label in selected
    )
'''

pattern = r"def generate_definition_answer\(evidence\):.*?(?=\n\nEXPLICIT_RESEARCH_GAP_PATTERN\s*=)"
updated, count = re.subn(
    pattern, lambda match: replacement.rstrip(),
    source, count=1, flags=re.S
)

if count != 1:
    raise SystemExit("No change made: function boundary not found.")

path.write_text(updated, encoding="utf-8")
print("Definition function updated successfully.")
