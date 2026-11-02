import os
import pandas as pd

from src.chunker import create_chunks
from src.pdf_processor import extract_text_from_pdf
from src.text_cleaner import clean_text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(BASE_DIR)

PAPERS_FOLDER = os.path.join(BASE_DIR, "dataset", "papers_verified")
METADATA_PATH = os.path.join(
    BASE_DIR, "dataset", "processed", "papers_metadata_verified.csv"
)
OUTPUT_PATH = os.path.join(
    BASE_DIR, "dataset", "processed", "chunks_verified.csv"
)

CHUNK_SIZE = 500
OVERLAP = 100

def main():
    if not os.path.isfile(METADATA_PATH):
        raise FileNotFoundError(f"Missing verified metadata: {METADATA_PATH}")

    metadata_df = pd.read_csv(METADATA_PATH)
    all_chunks = []
    processed = 0

    for _, row in metadata_df.iterrows():
        status = str(row.get("download_status", "")).strip().lower()
        filename = str(row.get("pdf_file", "")).strip()

        if status != "downloaded" or not filename:
            continue

        if os.path.basename(filename) != filename:
            print(f"SKIP unsafe filename: {filename}")
            continue

        pdf_path = os.path.join(PAPERS_FOLDER, filename)
        if not os.path.isfile(pdf_path):
            print(f"SKIP missing PDF: {filename}")
            continue

        paper_number = int(row["paper_number"])
        paper_id = f"P{paper_number:03d}"
        title = str(row.get("title", ""))
        authors = str(row.get("authors", ""))
        year = row.get("year", "")
        doi = str(row.get("doi", ""))
        paper_url = str(row.get("paper_url", ""))

        print(f"\nProcessing {paper_id}: {title}")
        pages = extract_text_from_pdf(pdf_path)
        paper_chunk_count = 0

        for page in pages:
            page_number = page["page_number"]
            cleaned_text = clean_text(page["text"])
            if not cleaned_text:
                continue

            chunks = create_chunks(
                cleaned_text,
                chunk_size=CHUNK_SIZE,
                overlap=OVERLAP,
            )

            for chunk_number, chunk in enumerate(chunks, start=1):
                all_chunks.append({
                    "paper_id": paper_id,
                    "file_name": filename,
                    "title": title,
                    "authors": authors,
                    "year": year,
                    "doi": doi,
                    "paper_url": paper_url,
                    "page_number": page_number,
                    "chunk_id": f"{paper_id}_P{page_number}_C{chunk_number}",
                    "text": chunk,
                })
                paper_chunk_count += 1

        processed += 1
        print(f"Pages: {len(pages)} | Chunks: {paper_chunk_count}")

    if not all_chunks:
        raise RuntimeError("No chunks generated; output file was not written.")

    df = pd.DataFrame(all_chunks)

    # Refuse to overwrite an earlier verified output.
    if os.path.exists(OUTPUT_PATH):
        raise FileExistsError(
            f"{OUTPUT_PATH} already exists. Inspect or back it up before retrying."
        )

    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8")
    print("\nVERIFIED PROCESSING COMPLETE")
    print(f"Papers processed: {processed}")
    print(f"Total chunks: {len(df)}")
    print(f"Output: {OUTPUT_PATH}")
    print("\nChunks by paper:")
    print(df.groupby(["paper_id", "title"]).size().to_string())

if __name__ == "__main__":
    main()
