import os
import requests
import pandas as pd


# ==================================================
# PATHS
# ==================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPERS_FOLDER = os.path.join(BASE_DIR, "dataset", "papers")

METADATA_PATH = os.path.join(
    BASE_DIR, "dataset", "processed", "papers_metadata.csv"
)

# ==================================================
# DOWNLOAD PDF
# ==================================================

def download_pdf_bytes(pdf_url, timeout=30, max_bytes=40 * 1024 * 1024):
    """Download one PDF into memory; never writes into an existing corpus."""
    if not pdf_url:
        raise ValueError("No PDF URL was provided.")
    response = requests.get(
        pdf_url,
        timeout=timeout,
        stream=True,
        headers={"User-Agent": "RAGAcademicResearchAssistant/1.0"},
    )
    try:
        response.raise_for_status()
        declared_size = response.headers.get("Content-Length")
        if declared_size and int(declared_size) > max_bytes:
            raise ValueError("PDF exceeds the 40 MB per-paper download limit.")
        content = bytearray()
        for block in response.iter_content(chunk_size=64 * 1024):
            if not block:
                continue
            content.extend(block)
            if len(content) > max_bytes:
                raise ValueError("PDF exceeds the 40 MB per-paper download limit.")
    finally:
        response.close()
    if not content.startswith(b"%PDF"):
        raise ValueError("The returned content is not a PDF.")
    return bytes(content)

def download_paper_pdf(
    pdf_url,
    paper_number,
    expected_title="",
    max_bytes=40 * 1024 * 1024,
):

    if not pdf_url:
        return None

    try:

        pdf_data = download_pdf_bytes(pdf_url, timeout=30, max_bytes=max_bytes)
        if expected_title:
            import re, pymupdf
            with pymupdf.open(stream=pdf_data, filetype="pdf") as doc:
                p1 = doc[0].get_text("text") if len(doc) else ""
            tw = set(re.findall(r"[a-z0-9]+", str(expected_title).casefold()))
            pw = set(re.findall(r"[a-z0-9]+", p1[:5000].casefold()))
            if len(tw) >= 3 and (len(tw & pw) / len(tw)) < 0.72:
                print(f"Skipped paper {paper_number}: PDF page-1 title mismatch.")
                return None
        os.makedirs(PAPERS_FOLDER, exist_ok=True)
        file_name = f"paper_{paper_number:03d}.pdf"
        file_path = os.path.join(PAPERS_FOLDER, file_name)
        with open(file_path, "wb") as file:
            file.write(pdf_data)

        print(
            f"Downloaded: {file_name}"
        )

        return file_path

    except (requests.RequestException, ValueError) as error:

        print(
            f"Download failed for paper "
            f"{paper_number}: {error}"
        )

        return None


# ==================================================
# LOAD RANKED PAPERS
# ==================================================

def load_ranked_papers():

    if not os.path.exists(
        METADATA_PATH
    ):

        print(
            "\nERROR: Metadata file not found:"
        )

        print(
            METADATA_PATH
        )

        print(
            "\nPlease run:"
        )

        print(
            "python src\\academic_search.py"
        )

        return None

    try:

        df = pd.read_csv(
            METADATA_PATH
        )

    except Exception as error:

        print(
            "\nERROR: Could not read metadata:"
        )

        print(error)

        return None

    if df.empty:

        print(
            "\nERROR: Metadata file is empty."
        )

        return None

    return df


# ==================================================
# COLLECT PAPERS
# ==================================================

def collect_papers():

    print(
        "\nLoading ranked academic papers..."
    )

    metadata_df = load_ranked_papers()

    if metadata_df is None:
        return

    print(
        f"\nFound {len(metadata_df)} "
        "ranked papers in metadata."
    )

    print(
        "\nUsing papers from:"
    )

    print(
        METADATA_PATH
    )

    # --------------------------------------------------
    # Create string columns BEFORE assigning values.
    # This prevents pandas dtype errors when values
    # such as "" are assigned to originally empty columns.
    # --------------------------------------------------

    if "pdf_file" not in metadata_df.columns:

        metadata_df["pdf_file"] = ""

    else:

        metadata_df["pdf_file"] = (
            metadata_df["pdf_file"]
            .fillna("")
            .astype(str)
        )

    if "download_status" not in metadata_df.columns:

        metadata_df["download_status"] = ""

    else:

        metadata_df["download_status"] = (
            metadata_df["download_status"]
            .fillna("")
            .astype(str)
        )

    if "paper_number" not in metadata_df.columns:
        metadata_df["paper_number"] = range(1, len(metadata_df) + 1)
    else:
        nums = pd.to_numeric(metadata_df["paper_number"], errors="coerce")
        next_id = int(nums.max()) + 1 if nums.notna().any() else 1
        fixed = []
        for val in nums:
            if pd.notna(val) and int(val) > 0:
                fixed.append(int(val))
            else:
                fixed.append(next_id)
                next_id += 1
        metadata_df["paper_number"] = fixed

    print(
        "\nTrying papers with available PDFs..."
    )

    downloaded_count = 0

    # ==================================================
    # PROCESS EACH PAPER
    # ==================================================

    for index, row in metadata_df.iterrows():

        paper_number = int(row["paper_number"])

        title = str(
            row.get(
                "title",
                ""
            )
        )

        pdf_url = row.get(
            "pdf_url"
        )

        # --------------------------------------------------
        # Handle NaN / None safely
        # --------------------------------------------------

        if pd.isna(pdf_url):

            pdf_url = None

        else:

            pdf_url = str(
                pdf_url
            ).strip()

            if not pdf_url:
                pdf_url = None

        print(
            f"\nTrying paper {paper_number}:"
        )

        print(
            title
        )

        # --------------------------------------------------
        # No PDF URL
        # --------------------------------------------------

        if not pdf_url:

            print(
                f"No PDF URL available "
                f"for paper {paper_number}."
            )

            metadata_df.at[
                index,
                "pdf_file"
            ] = ""

            metadata_df.at[
                index,
                "download_status"
            ] = "No PDF URL"

            continue

        # --------------------------------------------------
        # Download
        # --------------------------------------------------

        downloaded_path = download_paper_pdf(pdf_url, paper_number, expected_title=title)

        # --------------------------------------------------
        # Save status
        # --------------------------------------------------

        if downloaded_path:

            downloaded_count += 1

            pdf_file = (
                os.path.basename(
                    downloaded_path
                )
            )

            metadata_df.at[
                index,
                "pdf_file"
            ] = pdf_file

            metadata_df.at[
                index,
                "download_status"
            ] = "Downloaded"

        else:

            metadata_df.at[
                index,
                "pdf_file"
            ] = ""

            metadata_df.at[
                index,
                "download_status"
            ] = "Not Downloaded"

    # ==================================================
    # SAVE UPDATED METADATA
    # ==================================================

    os.makedirs(os.path.dirname(METADATA_PATH), exist_ok=True)
    metadata_df.to_csv(
        METADATA_PATH,
        index=False,
        encoding="utf-8"
    )

    # ==================================================
    # SUMMARY
    # ==================================================

    print(
        "\n======================================"
    )

    print(
        "PAPER COLLECTION SUMMARY"
    )

    print(
        "======================================"
    )

    print(
        f"Total ranked papers: "
        f"{len(metadata_df)}"
    )

    print(
        f"PDFs downloaded: "
        f"{downloaded_count}"
    )

    print(
        "\nMetadata updated:"
    )

    print(
        METADATA_PATH
    )

    # ==================================================
    # DOWNLOADED PAPERS
    # ==================================================

    downloaded_papers = metadata_df[
        metadata_df["download_status"]
        == "Downloaded"
    ]

    if len(downloaded_papers) > 0:

        print(
            "\nDownloaded papers:"
        )

        for _, row in (
            downloaded_papers.iterrows()
        ):

            print(
                f"\nPaper "
                f"{row['paper_number']}"
            )

            print(
                f"Title: "
                f"{row['title']}"
            )

            print(
                f"Year: "
                f"{row['year']}"
            )

            print(
                f"Relevance: "
                f"{row.get('relevance_category', 'N/A')}"
            )

            print(
                f"Relevance Score: "
                f"{row.get('relevance_score', 'N/A')}"
            )

            print(
                f"DOI: "
                f"{row['doi']}"
            )

            print(
                f"PDF: "
                f"{row['pdf_file']}"
            )

    else:

        print(
            "\nNo accessible PDFs were downloaded."
        )


# ==================================================
# MAIN
# ==================================================

if __name__ == "__main__":

    print(
        "\n======================================"
    )

    print(
        "ACADEMIC PAPER COLLECTION"
    )

    print(
        "======================================"
    )

    print(
        "\nReading ranked papers from "
        "papers_metadata.csv..."
    )

    collect_papers()
