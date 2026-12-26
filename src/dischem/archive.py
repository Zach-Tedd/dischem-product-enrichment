"""Collect each product's own Dis-Chem page from the Internet Archive's Wayback Machine.

Why the archive: the live dischem.co.za answers automated requests from cloud servers with a bot
check (HTTP 403). The check was not bypassed; archived copies are used instead, and the live site
is never contacted by this module.

Exact-match rule: a page counts only if it shows the record's own SKU (see ``dischem.sku``).
Every saved page keeps its provenance - replay URL and capture timestamp - so the collection can be
re-checked and reproduced. Requests are paced and retried politely; runs are resumable.

    python -m dischem.archive collect --records data/Test_Masked.csv --out data/archive
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from dischem.sku import page_matches_sku, url_suffix

WAYBACK = "https://web.archive.org"
DOMAIN = "dischem.co.za"
PRODUCT_RE = re.compile(rf"^{re.escape(DOMAIN)}/[a-z0-9\-]+-(\d+)$")
USER_AGENT = "product-enrichment-research/1.0 (one request at a time)"
MAX_CANDIDATES = 3
MIN_NAME_OVERLAP = 0.4


@dataclass
class Fetcher:
    """Paced GET with backoff on 429/5xx; counts requests that gave up after all retries."""

    pause: float = 1.5
    tries: int = 4
    session: requests.Session = field(default_factory=requests.Session)
    failed: int = 0
    requests_made: int = 0

    def __post_init__(self) -> None:
        self.session.headers.update({"User-Agent": USER_AGENT})

    def get(self, url: str, params: dict[str, Any] | None = None) -> requests.Response | None:
        for attempt in range(1, self.tries + 1):
            try:
                resp = self.session.get(url, params=params, timeout=120)
            except requests.RequestException:
                time.sleep(10 * attempt * (self.pause > 0))
                continue
            self.requests_made += 1
            time.sleep(self.pause)
            if resp.status_code in (429, 502, 503, 504):
                time.sleep((60 if resp.status_code == 429 else 10) * attempt * (self.pause > 0))
                continue
            return resp
        self.failed += 1
        return None


def norm_url(url: str) -> str:
    """dischem.co.za/<slug>-<digits>, lower-case, no scheme/www/query/trailing slash."""
    url = url.split("?")[0].split("#")[0].strip().rstrip("/")
    return re.sub(r"^https?://(www\.)?", "", url, flags=re.I).lower()


def words(text: Any) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", str(text).lower()))


def list_archived_products(fetch: Fetcher, base: str = WAYBACK) -> list[str]:
    """Every archived product-page URL on the domain (status 200, HTML), via the CDX index."""
    params: dict[str, Any] = {
        "url": f"{DOMAIN}/*",
        "fl": "original",
        "collapse": "urlkey",
        "filter": ["statuscode:200", "mimetype:text/html"],
    }
    resp = fetch.get(f"{base}/cdx/search/cdx", {"url": f"{DOMAIN}/*", "showNumPages": "true"})
    try:
        pages = int(resp.text.strip()) if resp is not None and resp.status_code == 200 else 0
    except ValueError:
        pages = 0
    urls: list[str] = []
    for page in range(min(pages, 300)):
        r = fetch.get(f"{base}/cdx/search/cdx", {**params, "page": str(page)})
        if r is not None and r.status_code == 200:
            urls += [ln.strip() for ln in r.text.splitlines() if ln.strip()]
    return sorted({norm_url(u) for u in urls if PRODUCT_RE.match(norm_url(u))})


def captures(fetch: Fetcher, url: str, base: str = WAYBACK) -> list[tuple[str, str]]:
    """(timestamp, original) of status-200 captures, newest first."""
    resp = fetch.get(
        f"{base}/cdx/search/cdx",
        {"url": url, "output": "json", "fl": "timestamp,original,statuscode", "filter": "statuscode:200"},
    )
    if resp is None or resp.status_code != 200 or not resp.text.strip():
        return []
    try:
        rows = resp.json()
    except ValueError:
        return []
    return [(row[0], row[1]) for row in rows[1:]][::-1]


def fetch_capture(fetch: Fetcher, timestamp: str, original: str, base: str = WAYBACK) -> tuple[str | None, str | None]:
    """Raw archived HTML (id_ = no archive toolbar). A partial timestamp redirects to the nearest capture."""
    resp = fetch.get(f"{base}/web/{timestamp}id_/{original}")
    if resp is None or resp.status_code != 200:
        return None, None
    m = re.search(r"/web/(\d{14})id_/", resp.url)
    return (m.group(1) if m else timestamp), resp.text


def compact(html_text: str) -> dict[str, Any]:
    """Small analysis view of a page: title, meta tags, product JSON-LD and visible text."""
    import html as html_lib

    out: dict[str, Any] = {}
    m = re.search(r"<title[^>]*>(.*?)</title>", html_text, re.S | re.I)
    out["title"] = html_lib.unescape(m.group(1)).strip() if m else None
    metas: dict[str, str] = {}
    for tag in re.findall(r"<meta\b[^>]*>", html_text, re.I):
        key = re.search(r'(?:name|property)\s*=\s*"([^"]+)"', tag, re.I)
        val = re.search(r'content\s*=\s*"([^"]*)"', tag, re.I)
        if key and val and re.search(r"description|title|og:|product", key.group(1), re.I):
            metas[key.group(1)] = html_lib.unescape(val.group(1))
    out["meta"] = metas
    out["json_ld"] = [
        j.strip()[:20000]
        for j in re.findall(r"<script[^>]*application/ld\+json[^>]*>(.*?)</script>", html_text, re.S | re.I)
        if "roduct" in j
    ]
    text = re.sub(r"<(script|style|noscript|svg|template)\b.*?</\1>", " ", html_text, flags=re.S | re.I)
    text = re.sub(r"<(br|/p|/div|/li|/tr|/h\d|/td|/th|/dt|/dd)\b[^>]*>", "\n", text, flags=re.I)
    text = html_lib.unescape(re.sub(r"<[^>]+>", " ", text))
    lines = [re.sub(r"[ \t\r\f\v]+", " ", ln).strip() for ln in text.split("\n")]
    out["text"] = "\n".join(ln for ln in lines if ln)[:60000]
    return out


def candidates(name: str, brand: str, article_id: str, by_suffix: dict[str, list[str]]) -> list[str]:
    """Archived URLs with the article's 3-digit suffix, ranked by product-name word overlap."""
    name_words = words(name) | words(brand)
    scored = sorted(
        (
            (len(name_words & words(u.rsplit("/", 1)[-1].replace("-", " "))) / max(1, len(name_words)), u)
            for u in by_suffix.get(url_suffix(article_id), [])
        ),
        reverse=True,
    )
    good = [u for s, u in scored if s >= MIN_NAME_OVERLAP][:MAX_CANDIDATES]
    return good or [u for _, u in scored[:1]]


def match_record(fetch: Fetcher, article_id: str, urls: Iterable[str], base: str = WAYBACK) -> dict[str, Any]:
    """Try the newest capture of each candidate, then up to two older ones; accept on exact SKU."""
    before = fetch.failed
    for url_key in urls:
        url = "https://www." + url_key if not url_key.startswith("http") else url_key
        ts, html_text = fetch_capture(fetch, "2026", url, base)
        tries = [(ts, html_text)]
        if not page_matches_sku(html_text, article_id):
            tries += [(t, None) for t, _ in captures(fetch, url, base) if t != ts][:2]
        for timestamp, page in tries:
            if timestamp is None:
                continue
            if page is None:
                timestamp, page = fetch_capture(fetch, timestamp, url, base)
            if page_matches_sku(page, article_id):
                return {
                    "status": "matched",
                    "url": url,
                    "html": page,
                    "capture": {"timestamp": timestamp, "replay": f"{WAYBACK}/web/{timestamp}id_/{url}"},
                }
    return {"status": "error" if fetch.failed > before else "not_found", "url": None, "html": None, "capture": None}


def collect(records: pd.DataFrame, out_dir: Path, fetch: Fetcher | None = None, base: str = WAYBACK) -> dict[str, Any]:
    """Match every record to an archived page. Resumable: finished records are skipped."""
    fetch = fetch or Fetcher()
    out_dir.mkdir(parents=True, exist_ok=True)
    inventory_path = out_dir / "archive_inventory.json"
    if inventory_path.exists():
        inventory = json.loads(inventory_path.read_text())
    else:
        inventory = list_archived_products(fetch, base)
        if inventory:
            inventory_path.write_text(json.dumps(inventory))
    by_suffix: dict[str, list[str]] = {}
    for url in inventory:
        m = PRODUCT_RE.match(url)
        if m:
            by_suffix.setdefault(m.group(1)[-3:], []).append(url)

    full_path, compact_path = out_dir / "archive_pages.jsonl.gz", out_dir / "archive_pages_compact.jsonl.gz"
    done: set[str] = set()
    if full_path.exists():
        with gzip.open(full_path, "rt") as fh:
            done = {d["record_id"] for d in map(json.loads, fh) if d["status"] != "error"}
    stats: dict[str, int] = {}
    with gzip.open(full_path, "at") as full, gzip.open(compact_path, "at") as small:
        for _, row in records.iterrows():
            rid = str(row["record_id"]).strip()
            if rid in done:
                continue
            urls = candidates(str(row["Product Name"]), str(row.get("T_BRAND", "")), rid, by_suffix)
            result = match_record(fetch, rid, urls, base) if urls else {"status": "no_candidate"}
            rec = {"record_id": rid, "url": None, "html": None, "capture": None, **result}
            stats[rec["status"]] = stats.get(rec["status"], 0) + 1
            full.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if rec["status"] == "matched":
                small.write(
                    json.dumps(
                        {"record_id": rid, "url": rec["url"], "capture": rec["capture"], **compact(rec["html"])},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    report = {
        "inventory_urls": len(inventory),
        "stats": stats,
        "requests": fetch.requests_made,
        "requests_failed": fetch.failed,
    }
    (out_dir / "archive_report.json").write_text(json.dumps(report, indent=1))
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect", help="match records to archived product pages")
    c.add_argument("--records", required=True, type=Path, help="competition CSV with record_id, Product Name")
    c.add_argument("--out", required=True, type=Path)
    c.add_argument("--pause", type=float, default=1.5, help="seconds between requests")
    args = parser.parse_args(argv)
    records = pd.read_csv(args.records, dtype=str, keep_default_na=False)
    print(json.dumps(collect(records, args.out, Fetcher(pause=args.pause)), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
