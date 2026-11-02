from pathlib import Path

path = Path("src/paper_drafter.py")
source = path.read_text(encoding="utf-8")

anchor = "    # Do not turn a collection of excerpts into a fabricated abstract,"
if source.count(anchor) != 1:
    raise SystemExit("Expected insertion point not found exactly once.")

print("Patch pre-check passed. No project files changed.")
