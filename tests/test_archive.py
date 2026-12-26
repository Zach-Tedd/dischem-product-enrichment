from typing import Any

import pandas as pd

from dischem.archive import Fetcher, candidates, collect, compact, match_record, norm_url


class FakeResponse:
    def __init__(self, text: str, url: str = "", status: int = 200) -> None:
        self.text, self.url, self.status_code = text, url, status

    def json(self) -> Any:
        import json

        return json.loads(self.text)


class FakeFetcher(Fetcher):
    """Serves a two-page archive: a sibling variant (wrong SKU) and the real page."""

    def get(self, url: str, params: dict[str, Any] | None = None) -> Any:
        params = params or {}
        if url.endswith("/cdx/search/cdx"):
            if params.get("showNumPages"):
                return FakeResponse("1")
            if params.get("output") == "json":
                return FakeResponse('[["timestamp","original","statuscode"],["20240101000000","u","200"]]')
            return FakeResponse(
                "https://www.dischem.co.za/zeta-oat-crunch-honey-500g-202\n"
                "https://www.dischem.co.za/zeta-oat-crunch-500g-202\nhttps://www.dischem.co.za/about-us\n"
            )
        if "honey" in url:
            return FakeResponse("<html>SKU 000000000000999202</html>", url="/web/20250101000000id_/x")
        return FakeResponse(
            "<html><title>Zeta</title><body><div>Product Details</div><p>Oat clusters</p>"
            "SKU 000000000000200202</body></html>",
            url="/web/20250202000000id_/x",
        )


def test_norm_url() -> None:
    assert norm_url("https://www.DisChem.co.za/abc-202/?x=1") == "dischem.co.za/abc-202"


def test_candidates_rank_by_name_overlap() -> None:
    by_suffix = {"202": ["dischem.co.za/other-thing-202", "dischem.co.za/zeta-oat-crunch-500g-202"]}
    assert candidates("Zeta Oat Crunch 500g", "Zeta", "200202", by_suffix)[0].endswith("zeta-oat-crunch-500g-202")


def test_match_record_skips_wrong_sku_variant() -> None:
    fetch = FakeFetcher(pause=0)
    urls = ["dischem.co.za/zeta-oat-crunch-honey-500g-202", "dischem.co.za/zeta-oat-crunch-500g-202"]
    result = match_record(fetch, "200202", urls)
    assert result["status"] == "matched" and result["url"].endswith("zeta-oat-crunch-500g-202")
    assert result["capture"]["timestamp"] == "20250202000000"


def test_collect_end_to_end_offline(tmp_path: Any) -> None:
    records = pd.DataFrame([{"record_id": "200202", "Product Name": "Zeta Oat Crunch 500g", "T_BRAND": "Zeta"}])
    report = collect(records, tmp_path, FakeFetcher(pause=0))
    assert report["stats"] == {"matched": 1} and report["inventory_urls"] == 2
    again = collect(records, tmp_path, FakeFetcher(pause=0))  # resumable: nothing redone
    assert again["stats"] == {}


def test_compact_keeps_visible_text() -> None:
    page = compact("<html><title>T</title><script>x()</script><div>Hello</div><p>World</p></html>")
    assert page["title"] == "T" and page["text"] == "T Hello\nWorld"
