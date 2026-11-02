from pathlib import Path

path = Path("src/paper_drafter.py")
source = path.read_text(encoding="utf-8")

old_gap = '''_GAP_PATTERN = re.compile(
    r"\\b(?:research gap|gap in (?:the )?(?:literature|research)|"
    r"underexplored|unexplored|few studies|little research|"
    r"not been studied|remains unclear|lacking (?:a )?(?:systematic )?)\\b",
    re.IGNORECASE,
)
'''

new_gap = r'''_GAP_PATTERN = re.compile(
    r"\b(?:research gaps?|gaps? in (?:the )?(?:literature|research)|"
    r"underexplored|unexplored|few studies|little research|"
    r"not been studied|remains unclear|"
    r"lack of (?:a |an )?(?:standardized? |comprehensive |systematic )?"
    r"(?:benchmarks?|metrics?|evaluation|evidence|research|frameworks?)|"
    r"lacking (?:a |an )?(?:systematic |standardized |comprehensive )?"
    r"(?:benchmark\w*|metric\w*|evaluation|evidence|framework\w*|synthesis)|"
    r"absence of (?:standardized? )?(?:benchmarks?|metrics?|evaluation)|"
    r"insufficient (?:research|evidence|evaluation|benchmarks?|metrics?))\b",
    re.IGNORECASE,
)
'''

old_direction = '''_DIRECTION_PATTERN = re.compile(
    r"\\b(?:future (?:work|research|direction|trend)|further research|"
    r"should be explored|merits further investigation)\\b",
    re.IGNORECASE,
)
'''

new_direction = r'''_DIRECTION_PATTERN = re.compile(
    r"\b(?:future (?:work|research|directions?|trends?|studies)|"
    r"further research|future investigations?|"
    r"should be explored|merits further investigation|"
    r"warrants? further (?:study|research|investigation)|"
    r"remain(?:s)? to be investigated|"
    r"needs? further (?:study|research|evaluation)|"
    r"future work should|"
    r"an area for future (?:work|research|investigation))\b",
    re.IGNORECASE,
)
'''

for old, label in (
    (old_gap, "research-gap pattern"),
    (old_direction, "future-direction pattern"),
):
    if source.count(old) != 1:
        raise SystemExit(
            f"Patch stopped: {label} was not found exactly once. "
            "No source changes were made."
        )

updated = source.replace(old_gap, new_gap, 1)
updated = updated.replace(old_direction, new_direction, 1)
path.write_text(updated, encoding="utf-8")
print("Research-gap and future-direction patterns updated.")
