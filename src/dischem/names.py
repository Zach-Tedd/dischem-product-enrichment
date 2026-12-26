"""online_name rule: the record's own product name with its casing tidied.

On the 14 labelled template rows, 13 reference names are exactly the record name after this tidy.
"""

from __future__ import annotations

import re
import unicodedata

ACRONYMS = {
    "SPF", "UV", "UVA", "UVB", "USB", "LED", "XL", "XXL", "XS", "BPA", "DHA", "EPA", "EDP", "EDT",
    "AHA", "BHA", "PH", "Q10", "UTI", "ADHD", "HD", "CBD", "MCT", "SA", "UK", "USA", "II", "III",
    "IV", "VIT",
}  # fmt: skip
SIZE_TOKEN = re.compile(r"\d+(?:[.,]\d+)?(ML|L|G|KG|MG|S|'S)")


def _fix_word(word: str, mostly_caps: bool) -> str:
    core = re.sub(r"[^A-Za-z]", "", word)
    if not core or core.upper() in ACRONYMS:
        return word
    if SIZE_TOKEN.fullmatch(word.upper()):  # 100ML -> 100ml, 8'S -> 8's
        return word.lower()
    if core.isupper() and (len(core) >= 4 or mostly_caps):
        return word[:1] + word[1:].lower() if word[:1].isalpha() else word.capitalize()
    return word


def tidy_name(name: str) -> str:
    """Collapse spaces, drop accents (Nûby -> Nuby), lower-case shouted words, keep acronyms."""
    text = re.sub(r"\s+", " ", str(name)).strip()
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    letters = [c for c in text if c.isalpha()]
    mostly_caps = bool(letters) and sum(c.isupper() for c in letters) / len(letters) > 0.7
    text = " ".join(_fix_word(w, mostly_caps) for w in text.split(" "))
    return re.sub(r"(\d)-In-(\d)", r"\1-in-\2", text)
