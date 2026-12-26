import math
import re


def clean_text(text):
    """Clean extracted academic paper text; None/missing fields become "".

    Scholarly APIs (OpenAlex/Crossref) routinely return None for doi,
    pdf_url, year, authors or abstract. Coercing here means one record
    with missing fields can never crash a whole multi-paper analysis.
    """
    if text is None:
        return ""
    if isinstance(text, float) and math.isnan(text):
        return ""
    if isinstance(text, (list, tuple, set)):
        text = ", ".join(clean_text(item) for item in text if clean_text(item))
    elif not isinstance(text, str):
        text = str(text)
    if text.strip().casefold() in {"nan", "none", "nat"}:
        return ""
    return re.sub(r"\s+", " ", text).strip()
