import os
import pandas as pd

if __package__:
    from .chunker import create_chunks
    from .pdf_processor import extract_text_from_pdf
    from .text_cleaner import clean_text
else:
    from chunker import create_chunks
    from pdf_processor import extract_text_from_pdf
    from text_cleaner import clean_text


# ==================================================
# PATHS
# ==================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPERS_FOLDER = os.path.join(BASE_DIR, "dataset", "papers")

OUTPUT_PATH = os.path.join(BASE_DIR, "dataset", "processed", "chunks.csv")
METADATA_PATH = os.path.join(
    BASE_DIR, "dataset", "processed", "papers_metadata.csv"
)


# ==================================================
# CHUNK SETTINGS
# ==================================================

CHUNK_SIZE = 500
OVERLAP = 100


def get_associated_papers(metadata_df, papers_folder):
    associated = []

    for _, row in metadata_df.iterrows():
        metadata = row.to_dict()
        file_name = str(metadata.get("pdf_file", "") or "").strip()
        status = str(metadata.get("download_status", "") or "").strip().lower()

        if status != "downloaded" or not file_name:
            continue

        if os.path.basename(file_name) != file_name:
            continue

        pdf_path = os.path.join(papers_folder, file_name)
        if not os.path.isfile(pdf_path):
            continue

        associated.append((file_name, metadata))

    return associated


# ==================================================
# PROCESS ALL PAPERS
# ==================================================

def process_all_papers():

    all_chunks = []


    # ------------------------------------------------
    # Load paper metadata
    # ------------------------------------------------

    if os.path.exists(METADATA_PATH):

        metadata_df = pd.read_csv(
            METADATA_PATH
        )

    else:
        metadata_df = pd.DataFrame()

        print(
            "Warning: papers_metadata.csv "
            "not found."
        )


    # ------------------------------------------------
    # Find PDFs
    # ------------------------------------------------

    paper_sources = get_associated_papers(
        metadata_df,
        PAPERS_FOLDER,
    )


    if not paper_sources:

        print(
            "No downloaded PDFs with explicit metadata associations found in:",
            PAPERS_FOLDER
        )

        return


    print(f"Found {len(paper_sources)} associated PDF files.")


    # ==================================================
    # PROCESS EACH PDF
    # ==================================================

    for file_name, metadata in paper_sources:

        pdf_path = os.path.join(
            PAPERS_FOLDER,
            file_name
        )

        paper_number = int(metadata["paper_number"])
        paper_id = f"P{paper_number:03d}"


        title = metadata.get(
            "title",
            ""
        )

        authors = metadata.get(
            "authors",
            ""
        )

        year = metadata.get(
            "year",
            ""
        )

        doi = metadata.get(
            "doi",
            ""
        )

        paper_url = metadata.get(
            "paper_url",
            ""
        )


        # ==================================================
        # DISPLAY PAPER
        # ==================================================

        print(
            "\n======================================"
        )

        print(
            f"Processing: {file_name}"
        )

        print(
            f"Paper ID: {paper_id}"
        )

        print(
            f"Title: {title}"
        )

        print(
            f"Year: {year}"
        )

        print(
            "======================================"
        )


        # ------------------------------------------------
        # Extract PDF text
        # ------------------------------------------------

        pages = extract_text_from_pdf(
            pdf_path
        )

        print(
            "Total pages:",
            len(pages)
        )


        paper_chunk_count = 0


        # ==================================================
        # PROCESS EACH PAGE
        # ==================================================

        for page in pages:

            page_number = page[
                "page_number"
            ]

            raw_text = page[
                "text"
            ]


            # ------------------------------------------------
            # Clean text
            # ------------------------------------------------

            cleaned_text = clean_text(
                raw_text
            )


            if not cleaned_text:

                continue


            # ------------------------------------------------
            # Create chunks
            # ------------------------------------------------

            chunks = create_chunks(
                cleaned_text,
                chunk_size=CHUNK_SIZE,
                overlap=OVERLAP
            )


            # ==================================================
            # STORE CHUNKS
            # ==================================================

            for chunk_number, chunk in enumerate(
                chunks,
                start=1
            ):

                chunk_record = {

                    "paper_id":
                        paper_id,

                    "file_name":
                        file_name,

                    "title":
                        title,

                    "authors":
                        authors,

                    "year":
                        year,

                    "doi":
                        doi,

                    "paper_url":
                        paper_url,

                    "page_number":
                        page_number,

                    "chunk_id":
                        (
                            f"{paper_id}_"
                            f"P{page_number}_"
                            f"C{chunk_number}"
                        ),

                    "text":
                        chunk
                }


                all_chunks.append(
                    chunk_record
                )


                paper_chunk_count += 1


        print(
            "Chunks created:",
            paper_chunk_count
        )


    # ==================================================
    # SAVE CHUNKS
    # ==================================================

    df = pd.DataFrame(
        all_chunks
    )


    df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8"
    )


    # ==================================================
    # FINAL SUMMARY
    # ==================================================

    print(
        "\n======================================"
    )

    print(
        "PROCESSING COMPLETE"
    )

    print(
        "======================================"
    )

    print(
        "Total PDF papers:",
        len(paper_sources)
    )

    print(
        "Total chunks:",
        len(df)
    )


    for _, row in df.head(3).iterrows():
        print("\nChunk ID:", row["chunk_id"])
        print("Paper ID:", row["paper_id"])
        print("Title:", row["title"])
        print("Year:", row["year"])
        print("Page:", row["page_number"])
        print("Text:")
        print(row["text"][:500])


# ==================================================
# MAIN
# ==================================================

if __name__ == "__main__":

    process_all_papers()