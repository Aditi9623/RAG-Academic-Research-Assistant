from chunker import create_chunks


def test_create_chunks_splits_text():
    text = "one two three four five six seven eight ten"
    chunks = create_chunks(text, chunk_size=4, overlap=1)

    assert chunks == [
        "one two three four",
        "four five six seven",
        "seven eight ten",
    ]


def test_create_chunks_returns_empty_for_empty_text():
    assert create_chunks("") == []


def test_create_chunks_handles_text_smaller_than_chunk_size():
    assert create_chunks("one two three", chunk_size=5, overlap=1) == [
        "one two three"
    ]
