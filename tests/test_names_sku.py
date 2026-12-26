import pytest

from dischem.names import tidy_name
from dischem.sku import page_matches_sku, sku18, url_suffix


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("NÛBY  Avo Muncher", "Nuby Avo Muncher"),
        ("ACME GENTLE BABY WASH 400ML", "Acme Gentle Baby Wash 400ml"),
        ("Labello SPF30 3-In-1 Balm", "Labello SPF30 3-in-1 Balm"),
        ("Zeta BPA Free Cup 8'S", "Zeta BPA Free Cup 8's"),
    ],
)
def test_tidy_name(raw: str, expected: str) -> None:
    assert tidy_name(raw) == expected


def test_sku18_pads_to_18_digits() -> None:
    assert sku18("416241") == "000000000000416241"
    assert sku18(453331002) == "000000000453331002"
    with pytest.raises(ValueError):
        sku18("abc")


def test_url_suffix_is_last_three_digits() -> None:
    assert url_suffix("416241") == "241"


def test_page_match_accepts_exact_and_rejects_sibling_variant() -> None:
    assert page_matches_sku("<td>SKU</td><td>000000000000416241</td>", "416241")
    assert page_matches_sku("SKU: 416241 Barcode", "416241")
    # a sibling variant shares the URL suffix but not the SKU
    assert not page_matches_sku("SKU: 000000000000417241", "416241")
    assert not page_matches_sku(None, "416241")
