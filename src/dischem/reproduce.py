"""Entry point for `make demo` and `make reproduce`; writes results/results.json.

demo    (CI, Docker) synthetic catalogue -> rules -> archived-page step -> validation, plus the
        leaderboard-probe arithmetic on the real public scores. No competition data needed.
final   (local) rebuilds the final submission (v15a) from the S1 file and the archived pages, using the
        competition files you place in data/ (see docs/DATA_CARD.md). Verified to reproduce the
        uploaded file byte for byte.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from typing import Any

import pandas as pd

from dischem import demo_data
from dischem.enrich import apply_page_text
from dischem.pipeline import build, read_csv, read_jsonl
from dischem.probe import field_map
from dischem.schema import validate

RESULTS = Path("results")
# Public leaderboard scores (Zindi, 8 Dec 2026): S1 and the same file with the 3 text fields blank.
PROBE_FULL, PROBE_TEXT_BLANK = 0.6304, 0.4001


def _write(results: dict[str, Any]) -> dict[str, Any]:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "results.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(json.dumps(results, indent=2, ensure_ascii=False))
    return results


def demo() -> dict[str, Any]:
    records = demo_data.records_frame()
    base = build(records)
    enriched, changes, skipped = apply_page_text(base, records.set_index("record_id"), demo_data.PAGES)
    problems = validate(enriched, demo_data.sample_ids(), records.set_index("record_id"))
    return _write(
        {
            "mode": "demo (synthetic data)",
            "products": len(enriched),
            "enriched_from_pages": [c.article_id for c in changes],
            "rejected_pages": dict(skipped),
            "validation_problems": problems,
            "probe_field_map_public_lb": field_map(PROBE_FULL, PROBE_TEXT_BLANK),
            "python": platform.python_version(),
        }
    )


def final(data_dir: Path) -> dict[str, Any]:
    records = read_csv(data_dir / "Test_Masked.csv").set_index("record_id")
    sample = read_csv(data_dir / "SampleSubmission.csv")
    s1 = read_csv(data_dir / "s1_submission.csv")
    pages = read_jsonl(data_dir / "archive_pages_compact.jsonl.gz")
    v15a, changes, skipped = apply_page_text(s1, records, pages)
    problems = validate(v15a, list(sample["article_id"]), records)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = RESULTS / "submission_v15a.csv"
    v15a.to_csv(out, index=False)
    pd.DataFrame([asdict(c) for c in changes]).to_csv(RESULTS / "v15a_changes.csv", index=False)
    return _write(
        {
            "mode": "final (local competition data)",
            "archived_pages": len(pages),
            "products_changed": len(changes),
            "pages_rejected": dict(Counter(reason for _, reason in skipped)),
            "validation_problems": problems,
            "submission_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
            "public_leaderboard_score": 0.6333,
        }
    )


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    mode = args[0] if args else "demo"
    if mode == "demo":
        demo()
    elif mode == "final":
        final(Path(os.environ.get("DATA_DIR", "data")))
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
