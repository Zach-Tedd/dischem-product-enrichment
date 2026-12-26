"""Turn an archived product page into submission text.

Input is the page's visible text (title, sections, "More Info" table). Output is a short and a long
description in the page's own wording - rules only, no model - plus a quality gate that rejects pages
which are not a usable description (name-only text, delivery or regulatory notices, wrong product).
"""

from __future__ import annotations

import html
import re
import unicodedata

SECTION_HEADS = {
    "Product Details", "Specifications", "Ingredients", "Nutritional Information", "More Info",
    "Warnings", "Directions", "Description", "Usage", "Storage",
}  # fmt: skip
INLINE_LABELS = (
    r"(Description|Ingredients|Specifications|Directions|Directions for use|How to use|Warnings?"
    r"|Key Features|Features|Benefits)"
)
BOILERPLATE = re.compile(
    r"(delivery period|assembly services|^category [a-z]\b|complementary medicine\. formulations may be updated)",
    re.I,
)


def parse_sections(text: str) -> dict[str, str] | None:
    """Sections of a product page between 'Product Details' and the page footer; None if absent."""
    lines = text.split("\n")
    start = next((i for i, ln in enumerate(lines) if ln.strip() == "Product Details"), None)
    if start is None:
        return None
    end = next((i for i in range(start, len(lines)) if lines[i].startswith("Sign In or Register")), len(lines))
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in lines[start:end]:
        if line.strip() in SECTION_HEADS:
            current = line.strip()
            sections.setdefault(current, [])
        elif current:
            sections[current].append(line)
    return {k: "\n".join(v).strip() for k, v in sections.items()}


def more_info(sections: dict[str, str]) -> dict[str, str]:
    """The 'More Info' key/value list (SKU, barcode, pack size, ...)."""
    items = [ln for ln in sections.get("More Info", "").split("\n") if ln.strip()]
    return {items[i]: items[i + 1] for i in range(0, len(items) - 1, 2)}


def fix_mojibake(text: str) -> str:
    """Repair UTF-8 that was decoded as Latin-1 ('shampooâ\x80\x99s' -> "shampoo's")."""

    def repair(match: re.Match[str]) -> str:
        try:
            return match.group(0).encode("latin-1").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            return match.group(0)

    return re.sub(r"[\xc2-\xf4][\x80-\xbf]{1,3}", repair, text)


def clean(text: str) -> str:
    text = re.sub(r"[\u00ae\u2122\u00a9]", "", html.unescape(fix_mojibake(text)))
    text = unicodedata.normalize("NFKC", text).replace("\xa0", " ").replace("%%", "%")
    return re.sub(r"[ \t]+", " ", text).strip()


def split_inline(details: str) -> dict[str, list[str]]:
    """Details sometimes hold 'Description: ... Ingredients: ... Specifications: ...' in one block."""
    parts: dict[str, list[str]] = {"Description": []}
    current = "Description"
    for line in details.split("\n"):
        m = re.match(rf"^\s*{INLINE_LABELS}\s*:\s*(.*)$", line, re.I)
        if m:
            current = m.group(1).title()
            parts.setdefault(current, [])
            if m.group(2).strip():
                parts[current].append(m.group(2).strip())
        elif line.strip():
            parts[current].append(line.strip())
    return parts


def sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", text) if s.strip()]


def lines_to_prose(block: str) -> str:
    """Bullet lines -> sentences, each ending in punctuation."""
    out = []
    for raw in block.split("\n"):
        line = clean(raw).lstrip("•-*· ").strip()
        if not line:
            continue
        out.append(line if re.search(r"[.!?:;]$", line) else line + ".")
    return " ".join(out)


def n_words(text: str) -> int:
    return len(text.split())


def trim_words(text: str, max_words: int) -> str:
    """Whole sentences up to max_words; one over-long sentence is cut at the limit."""
    kept: list[str] = []
    for sentence in sentences(text):
        if kept and n_words(" ".join([*kept, sentence])) > max_words:
            break
        kept.append(sentence)
    result = " ".join(kept)
    if n_words(result) > max_words:
        result = " ".join(result.split()[:max_words]).rstrip(",;:") + "."
    return result


def compose(details: str, specs: str = "") -> tuple[str, str]:
    """(short, long) descriptions from the page's own words.

    short: first sentence (two if the first is under 12 words), at most 45 words.
    long: description body up to 130 words, plus usage directions (<= 60 words) when not already in it.
    """
    parts = split_inline(details)
    body = trim_words(lines_to_prose("\n".join(parts.get("Description", []))), 130)
    direction = ""
    for key in ("Directions", "Directions For Use", "How To Use"):
        if parts.get(key):
            direction = lines_to_prose("\n".join(parts[key]))
            break
    if not direction:
        direction = lines_to_prose(specs) if specs else lines_to_prose("\n".join(parts.get("Specifications", [])))
    found = sentences(body)
    short = found[0] if found else ""
    if n_words(short) < 12 and len(found) > 1:
        short = short + " " + found[1]
    short = trim_words(short, 45)
    long_ = body
    if direction and n_words(direction) <= 60 and direction[:40].lower() not in long_.lower():
        long_ = (long_ + " " + direction).strip()
    return short, long_


def usable(details: str, mismatched: bool = False) -> tuple[bool, str]:
    """Quality gate for page text. Returns (ok, reason)."""
    if mismatched:
        return False, "page text describes a different product (hand check)"
    if BOILERPLATE.search(details):
        return False, "boilerplate (delivery or regulatory notice), not a description"
    body = " ".join(split_inline(details).get("Description", []))
    if n_words(body) < 12:
        return False, "too short (name only or a fragment)"
    return True, ""
