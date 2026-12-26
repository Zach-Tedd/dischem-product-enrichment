"""Exact-product check for external pages.

A Dis-Chem article id is the retailer's SKU; product pages print it zero-padded to 18 digits
(article 416241 -> 000000000000416241). A page is accepted only if it carries the record's own SKU,
which rejects sibling variants (another flavour, colour or size) that share a name and a URL suffix.
"""

from __future__ import annotations

import re


def sku18(article_id: str | int) -> str:
    """The article id as the 18-digit SKU printed on product pages."""
    digits = re.sub(r"\D", "", str(article_id).strip())
    if not digits:
        raise ValueError(f"article id has no digits: {article_id!r}")
    return digits.lstrip("0").zfill(18)


def url_suffix(article_id: str | int) -> str:
    """Product URLs end in '-' + the last three digits of the article id."""
    return re.sub(r"\D", "", str(article_id))[-3:]


def page_matches_sku(html: str | None, article_id: str | int) -> bool:
    """True only when the page shows this exact SKU (padded, or after a 'SKU' label)."""
    if not html:
        return False
    rid = re.sub(r"\D", "", str(article_id)).lstrip("0")
    if sku18(rid) in html:
        return True
    return re.search(r"SKU[^0-9]{0,200}0*" + re.escape(rid) + r"\b", html) is not None
