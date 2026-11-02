from text_cleaner import clean_text


def test_clean_text_removes_extra_spaces_and_line_breaks():
    text = "  Retrieval-Augmented Generation\n\n combines   retrieval  with AI.  "

    assert clean_text(text) == "Retrieval-Augmented Generation combines retrieval with AI."


def test_clean_text_returns_empty_for_whitespace_only_text():
    assert clean_text("  \n\t  ") == ""


def test_clean_text_preserves_meaningful_text():
    text = "Academic research uses retrieved evidence."
    assert clean_text(text) == text
