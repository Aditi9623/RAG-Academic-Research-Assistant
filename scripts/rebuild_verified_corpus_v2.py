"""Rebuild the active 10-paper (616-chunk) corpus with verified PDF provenance."""
import csv, hashlib, re, shutil
from datetime import datetime, timezone
from pathlib import Path
import faiss, numpy as np, pandas as pd, pymupdf
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
PAPERS, VERIFIED_PAPERS = ROOT / "dataset" / "papers", ROOT / "dataset" / "papers_verified"
QUARANTINE, PROCESSED = ROOT / "dataset" / "papers_quarantined", ROOT / "dataset" / "processed"
CHUNKS_PATH, CHUNKS_VER_PATH = PROCESSED / "chunks.csv", PROCESSED / "chunks_verified.csv"
EMB_PATH, IDX_PATH = PROCESSED / "embeddings.npy", PROCESSED / "faiss_index.index"
META_PATH, META_VER_PATH = PROCESSED / "papers_metadata.csv", PROCESSED / "papers_metadata_verified.csv"
AUDIT_PATH = PROCESSED / "source_mapping_audit.csv"

EXPECTED_SHA16 = {
    PAPERS / "paper_003.pdf": "396a0fadeb4cd40f",
    PAPERS / "paper_005.pdf": "640237c20b8c1666",
    PAPERS / "paper_006.pdf": "36b31e6b19e93e45",
    PAPERS / "paper_007.pdf": "9aa853371a1c9702",
    PAPERS / "paper_008.pdf": "09e4d5d71f11e06a",
    PAPERS / "paper_009.pdf": "396a0fadeb4cd40f",
    PAPERS / "paper_010.pdf": "d2068edc08df316d",
    PAPERS / "paper_016.pdf": "782f80a02d6a067f",
    VERIFIED_PAPERS / "paper_008.pdf": "e0bbbd4701cc41af",
    VERIFIED_PAPERS / "paper_011.pdf": "9aa853371a1c9702",
    VERIFIED_PAPERS / "paper_012.pdf": "36b31e6b19e93e45",
    VERIFIED_PAPERS / "paper_013.pdf": "e8cfa0228ce54359",
    VERIFIED_PAPERS / "paper_014.pdf": "412fe79ea0bf192c",
}

NEW_PAPERS = [
    {"paper_number": "17", "title": "Large Language Models for Information Retrieval: A Survey",
     "authors": "Yutao Zhu, Huaying Yuan, Shuting Wang, Jiongnan Liu, Wenhan Liu, Chenlong Deng, Haonan Chen, Zheng Liu, Zhicheng Dou, Ji-Rong Wen",
     "year": "2023", "doi": "https://doi.org/10.48550/arXiv.2308.07107", "paper_url": "https://arxiv.org/abs/2308.07107",
     "open_access": "True", "pdf_url": "https://arxiv.org/pdf/2308.07107", "pdf_file": "paper_017.pdf", "download_status": "Downloaded"},
    {"paper_number": "18", "title": "Challenges and Applications of Large Language Models",
     "authors": "Jean Kaddour, Joshua Harris, Maximilian Mozes, Herbie Bradley, Roberta Raileanu, Robert McHardy",
     "year": "2023", "doi": "https://doi.org/10.48550/arXiv.2307.10169", "paper_url": "https://arxiv.org/abs/2307.10169",
     "open_access": "True", "pdf_url": "https://arxiv.org/pdf/2307.10169", "pdf_file": "paper_018.pdf", "download_status": "Downloaded"},
    {"paper_number": "19", "title": "Siren's Song in the AI Ocean: A Survey on Hallucination in Large Language Models",
     "authors": "Yue Zhang, Yafu Li, Leyang Cui, Deng Cai, Lemao Liu, Tingchen Fu, Xinting Huang, Enbo Zhao, Yu Zhang, Chen Xu, Yulong Chen, Longyue Wang, Anh Tuan Luu, Wei Bi, Freda Shi, Shuming Shi",
     "year": "2023", "doi": "https://doi.org/10.48550/arXiv.2309.01219", "paper_url": "https://arxiv.org/abs/2309.01219",
     "open_access": "True", "pdf_url": "https://arxiv.org/pdf/2309.01219", "pdf_file": "paper_019.pdf", "download_status": "Downloaded"},
]
ACTIVE_ORDER = ["P003", "P008", "P011", "P012", "P013", "P014", "P016", "P017", "P018", "P019"]

def sha256_full(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def read_csv_rows(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        return list(r), list(r.fieldnames or [])

def write_csv_rows(path: Path, rows, fieldnames):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

def verify_pdf_title_on_page1(pdf_path: Path, title: str, min_overlap: float = 0.72):
    with pymupdf.open(str(pdf_path)) as doc:
        p1 = re.sub(r"\s+", " ", doc[0].get_text("text")) if len(doc) else ""
        creation, pages = (doc.metadata or {}).get("creationDate", ""), len(doc)
    tw = set(re.findall(r"[a-z0-9]+", str(title or "").casefold()))
    pw = set(re.findall(r"[a-z0-9]+", p1[:6000].casefold()))
    ov = len(tw & pw) / len(tw) if tw else 0.0
    if ov < min_overlap:
        raise ValueError(f"Title check FAILED for {pdf_path.name}: overlap={ov:.2f}")
    return ov, pages, creation

def main():
    if (PAPERS / "paper_017.pdf").exists():
        print("Already migrated (paper_017.pdf exists). Stopping.")
        return

    print("[1/7] Checking source PDF SHA256 prefixes...")
    for path, exp in EXPECTED_SHA16.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing: {path}")
        got = sha256_full(path)[:16]
        if got != exp:
            raise ValueError(f"SHA256 mismatch on {path}: expected {exp}, got {got}")

    print("[2/7] Loading chunks and metadata...")
    main_chunks = pd.read_csv(CHUNKS_PATH, dtype=str, keep_default_na=False)
    ver_chunks = pd.read_csv(CHUNKS_VER_PATH, dtype=str, keep_default_na=False)
    meta_rows, meta_cols = read_csv_rows(META_PATH)
    ver_meta_rows, _ = read_csv_rows(META_VER_PATH)
    ver_by_num = {str(r["paper_number"]).strip(): r for r in ver_meta_rows}
    if len(main_chunks) != 516 or len(ver_chunks) != 233:
        raise ValueError(f"Unexpected counts: main={len(main_chunks)}, verified={len(ver_chunks)}")

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    bdir = PROCESSED / f"backup_before_v2_provenance_fix_{ts}"
    print(f"[3/7] Backing up to {bdir}...")
    (bdir / "papers").mkdir(parents=True, exist_ok=True)
    (bdir / "processed").mkdir(parents=True, exist_ok=True)
    for pdf in PAPERS.glob("*.pdf"):
        shutil.copy2(pdf, bdir / "papers" / pdf.name)
    for fn in ("chunks.csv", "embeddings.npy", "faiss_index.index", "papers_metadata.csv", "source_mapping_audit.csv"):
        if (PROCESSED / fn).is_file():
            shutil.copy2(PROCESSED / fn, bdir / "processed" / fn)

    print("[4/7] Organizing PDFs and updating papers_metadata.csv...")
    QUARANTINE.mkdir(parents=True, exist_ok=True)
    shutil.move(str(PAPERS / "paper_005.pdf"), str(PAPERS / "paper_017.pdf"))
    shutil.move(str(PAPERS / "paper_008.pdf"), str(PAPERS / "paper_018.pdf"))
    shutil.move(str(PAPERS / "paper_010.pdf"), str(PAPERS / "paper_019.pdf"))
    shutil.move(str(PAPERS / "paper_006.pdf"), str(QUARANTINE / "paper_006_shifted_copy_of_P012.pdf"))
    shutil.move(str(PAPERS / "paper_007.pdf"), str(QUARANTINE / "paper_007_shifted_copy_of_P011.pdf"))
    shutil.move(str(PAPERS / "paper_009.pdf"), str(QUARANTINE / "paper_009_duplicate_of_P003.pdf"))
    for num in ("008", "011", "012", "013", "014"):
        shutil.copy2(VERIFIED_PAPERS / f"paper_{num}.pdf", PAPERS / f"paper_{num}.pdf")

    updates = {
        "5": ("", "Local PDF mismatched; moved to P017 (arXiv:2308.07107v5). No verified PDF mapped."),
        "6": ("", "Local PDF mismatched; shifted copy of P012 quarantined. No verified PDF mapped."),
        "7": ("", "Local PDF mismatched; shifted copy of P011 quarantined. No verified PDF mapped."),
        "8": ("paper_008.pdf", "Downloaded"),
        "9": ("", "Exact duplicate of P003; quarantined. No verified PDF mapped."),
        "10": ("", "Local PDF mismatched; moved to P019 (arXiv:2309.01219v3). No verified PDF mapped."),
        "11": ("paper_011.pdf", "Downloaded"),
        "12": ("paper_012.pdf", "Downloaded"),
        "13": ("paper_013.pdf", "Downloaded"),
        "14": ("paper_014.pdf", "Downloaded"),
        "16": ("paper_016.pdf", "Downloaded"),
    }
    for row in meta_rows:
        num = str(row.get("paper_number", "")).strip()
        if num in ("11", "12", "13", "14") and num in ver_by_num:
            for c in ("title", "authors", "year", "doi", "paper_url", "pdf_url"):
                if c in meta_cols and ver_by_num[num].get(c):
                    row[c] = ver_by_num[num][c]
        if num in updates:
            row["pdf_file"], row["download_status"] = updates[num]
    existing = {str(r.get("paper_number", "")).strip() for r in meta_rows}
    for item in NEW_PAPERS:
        if item["paper_number"] not in existing:
            meta_rows.append({c: item.get(c, "") for c in meta_cols})
    meta_by_pid = {f"P{int(r['paper_number']):03d}": r for r in meta_rows}

    pdf_checks = {}
    for pid in ACTIVE_ORDER:
        mr = meta_by_pid[pid]
        ov, pages, creation = verify_pdf_title_on_page1(PAPERS / mr["pdf_file"], mr["title"])
        pdf_checks[pid] = (ov, pages, creation, sha256_full(PAPERS / mr["pdf_file"]))
        print(f"  VERIFIED {pid} | {mr['pdf_file']} | {pages:2d}p | overlap={ov:.2f} | sha={pdf_checks[pid][3][:12]}")

    print("[5/7] Assembling 616 verified chunks...")
    slices = [
        (main_chunks, "P003", "P003"), (ver_chunks, "P008", "P008"), (ver_chunks, "P011", "P011"),
        (ver_chunks, "P012", "P012"), (ver_chunks, "P013", "P013"), (ver_chunks, "P014", "P014"),
        (main_chunks, "P016", "P016"), (main_chunks, "P005", "P017"), (main_chunks, "P008", "P018"),
        (main_chunks, "P010", "P019"),
    ]
    out_cols, frames = list(main_chunks.columns), []
    for src, old_pid, new_pid in slices:
        part = src[src["paper_id"].astype(str).str.strip() == old_pid].copy().reset_index(drop=True)
        if part.empty:
            raise ValueError(f"Empty slice: {old_pid} -> {new_pid}")
        mr = meta_by_pid[new_pid]
        for k, v in [("paper_id", new_pid), ("file_name", mr["pdf_file"]), ("title", mr["title"]),
                     ("authors", mr["authors"]), ("year", str(mr["year"])), ("doi", mr["doi"]), ("paper_url", mr["paper_url"])]:
            part[k] = v
        if old_pid != new_pid:
            part["chunk_id"] = part["chunk_id"].str.replace(f"^{old_pid}_", f"{new_pid}_", regex=True)
        frames.append(part[out_cols])
    new_chunks = pd.concat(frames, ignore_index=True)
    if len(new_chunks) != 616 or new_chunks["chunk_id"].duplicated().any():
        raise ValueError(f"Chunk validation failed: len={len(new_chunks)}")

    print("[6/7] Re-encoding 616 chunks with all-MiniLM-L6-v2...")
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    vecs = np.asarray(
        embedder.encode(new_chunks["text"].fillna("").astype(str).tolist(),
                        batch_size=32, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=True),
        dtype=np.float32,
    )
    if vecs.shape != (616, 384) or not np.isfinite(vecs).all():
        raise ValueError(f"Bad embeddings: {vecs.shape}")
    idx = faiss.IndexFlatL2(384)
    idx.add(vecs)

    write_csv_rows(META_PATH, meta_rows, meta_cols)
    new_chunks.to_csv(CHUNKS_PATH, index=False, encoding="utf-8")
    np.save(EMB_PATH, vecs)
    faiss.write_index(idx, str(IDX_PATH))

    print("[7/7] Updating source_mapping_audit.csv...")
    audit_rows, audit_cols = read_csv_rows(AUDIT_PATH)
    log_entries = [
        ("P005", "P017", "arXiv:2308.07107v5", "Moved paper_005.pdf and 124 chunks to P017."),
        ("P006", "P012", "arXiv:2411.03538", "Quarantined shifted copy; verified PDF mapped to P012."),
        ("P007", "P011", "EMNLP 2025 Findings", "Quarantined shifted copy; verified PDF mapped to P011."),
        ("P008", "P008", "Koilada 5p verified PDF", "Moved Kaddour 72p to P018; copied verified P008 (10 chunks)."),
        ("P009", "P003", "Duplicate of P003", "Quarantined paper_009.pdf; 0 active chunks."),
        ("P010", "P019", "arXiv:2309.01219v3", "Moved paper_010.pdf and 73 chunks to P019."),
        ("P013", "P013", "Verified 40p PDF", "Copied verified PDF and 53 chunks."),
        ("P014", "P014", "Verified 25p PDF", "Copied verified PDF and 37 chunks."),
        ("P017", "P017", "arXiv:2308.07107v5", f"Created P017 (creationDate: {pdf_checks['P017'][2]})."),
        ("P018", "P018", "arXiv:2307.10169v1", f"Created P018 (creationDate: {pdf_checks['P018'][2]})."),
        ("P019", "P019", "arXiv:2309.01219v3", f"Created P019 (creationDate: {pdf_checks['P019'][2]})."),
    ]
    for rec_id, obs_pid, note, msg in log_entries:
        old_mr, obs_mr = meta_by_pid[rec_id], meta_by_pid[obs_pid]
        prev_title = ("Challenges and Applications of Large Language Models (old 72p paper_008.pdf)"
                      if rec_id == "P008" else "Added during v2 provenance rebuild"
                      if rec_id in ("P017", "P018", "P019") else old_mr["title"])
        audit_rows.append({
            "correction_date": "2026-12-19", "record_id": rec_id,
            "previous_catalog_identity": prev_title, "previous_doi": "" if rec_id in ("P017", "P018", "P019") else old_mr["doi"],
            "observed_pdf_identity": obs_mr["title"], "observed_pdf_doi": obs_mr["doi"],
            "verified_source_url": obs_mr["paper_url"], "corrected_mapping": msg,
            "sha256": pdf_checks[obs_pid][3].upper(),
            "notes": f"{note} | page1_overlap={pdf_checks[obs_pid][0]:.2f}",
        })
    write_csv_rows(AUDIT_PATH, audit_rows, audit_cols)

    print("\n=== DONE ===")
    print(f"Papers: {len(ACTIVE_ORDER)} | Chunks: {len(new_chunks)} | FAISS: {idx.ntotal}")
    print(f"Norms: min={np.linalg.norm(vecs, axis=1).min():.6f}, max={np.linalg.norm(vecs, axis=1).max():.6f}")
    print(new_chunks["paper_id"].value_counts().sort_index().to_string())
    print("dataset/papers:", sorted(p.name for p in PAPERS.glob("*.pdf")))

if __name__ == "__main__":
    main()
