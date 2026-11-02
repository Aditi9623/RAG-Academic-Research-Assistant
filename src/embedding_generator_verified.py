from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_PATH = BASE_DIR / "dataset" / "processed" / "chunks_verified.csv"
OUTPUT_PATH = BASE_DIR / "dataset" / "processed" / "embeddings_verified.npy"

def main():
    if not INPUT_PATH.is_file():
        raise FileNotFoundError(f"Verified chunks not found: {INPUT_PATH}")

    # Protect any existing output from accidental overwriting.
    if OUTPUT_PATH.exists():
        raise FileExistsError(
            f"{OUTPUT_PATH} already exists. Inspect or back it up before retrying."
        )

    df = pd.read_csv(INPUT_PATH)

    if df.empty or "text" not in df.columns:
        raise ValueError("Verified chunks are empty or missing the text column.")

    texts = df["text"].fillna("").astype(str).tolist()
    if any(not text.strip() for text in texts):
        raise ValueError("Empty text detected; refusing to generate embeddings.")

    print(f"Verified chunks: {len(texts)}")
    print("Loading embedding model: all-MiniLM-L6-v2")

    model = SentenceTransformer("all-MiniLM-L6-v2")

    print("Generating embeddings...")
    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    embeddings = np.asarray(embeddings, dtype=np.float32)

    if embeddings.ndim != 2 or embeddings.shape[0] != len(df):
        raise ValueError(f"Unexpected embedding shape: {embeddings.shape}")

    np.save(OUTPUT_PATH, embeddings)

    print("\nVERIFIED EMBEDDINGS COMPLETE")
    print("Embedding shape:", embeddings.shape)
    print("Data type:", embeddings.dtype)
    print("Saved to:", OUTPUT_PATH)

if __name__ == "__main__":
    main()
