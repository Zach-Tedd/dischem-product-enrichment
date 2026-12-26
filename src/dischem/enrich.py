"""Final step (v15a): descriptions from each product's archived page, for records with no description.

Only products whose own record has an empty Product Description are changed, and only their
short_description and long_description. Every other cell of the base submission is kept as is.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from dischem.pages import clean, compose, parse_sections, usable

# Pages whose description belongs to a different product (found in the hand check of all changes).
MISMATCHED_PAGES = {"159664": "page text describes psyllium husks; the product is flax powder"}


@dataclass
class Change:
    article_id: str
    url: str
    capture: str
    old_short: str
    new_short: str
    old_long: str
    new_long: str


def apply_page_text(
    base: pd.DataFrame,
    records: pd.DataFrame,
    pages: list[dict[str, Any]],
    mismatched: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, list[Change], list[tuple[str, str]]]:
    """Return (new submission, changes, skipped (article_id, reason)).

    base: submission frame (article_id + 10 fields, all str). records: competition records indexed by
    record_id (str). pages: archived-page records with record_id, url, capture and page text.
    """
    mismatched = MISMATCHED_PAGES if mismatched is None else mismatched
    out = base.copy()
    row_of = {str(a).lstrip("0"): i for i, a in zip(out.index, out["article_id"], strict=True)}
    changes: list[Change] = []
    skipped: list[tuple[str, str]] = []
    for page in pages:
        rid = str(page["record_id"]).strip()
        if rid.lstrip("0") not in row_of or rid not in records.index:
            continue
        if str(records.loc[rid, "Product Description"]).strip():
            continue  # the record already has a description: nothing to add
        sections = parse_sections(page.get("text", "")) or {}
        details = sections.get("Product Details", "").strip()
        if not details:
            continue
        details = clean(details)
        ok, reason = usable(details, mismatched=rid in mismatched)
        if not ok:
            skipped.append((rid, reason))
            continue
        specs = sections.get("Specifications", "").strip()
        short, long_ = compose(details, clean(specs) if specs else "")
        i = row_of[rid.lstrip("0")]
        capture = page.get("capture") or {}
        changes.append(
            Change(
                article_id=str(out.loc[i, "article_id"]),
                url=str(page.get("url", "")),
                capture=str(capture.get("replay", "")) if isinstance(capture, dict) else "",
                old_short=str(out.loc[i, "short_description"]),
                new_short=short,
                old_long=str(out.loc[i, "long_description"]),
                new_long=long_,
            )
        )
        out.loc[i, "short_description"] = short
        out.loc[i, "long_description"] = long_
    return out, changes, skipped
