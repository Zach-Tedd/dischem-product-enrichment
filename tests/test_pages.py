from dischem.pages import clean, compose, fix_mojibake, more_info, parse_sections, trim_words, usable

PAGE = (
    "Title\nProduct Details\nSoft silicone teether with a spinning wooden ring for little hands. "
    "Textured surfaces massage sore gums. Suitable from 3 months. BPA free.\n"
    "Specifications\nWash before first use\nMore Info\nSKU:\n000000000000300303\nPack Size:\n1EA\n"
    "Sign In or Register\nFooter"
)


def test_parse_sections_and_more_info() -> None:
    sections = parse_sections(PAGE)
    assert sections is not None
    assert sections["Product Details"].startswith("Soft silicone teether")
    assert sections["Specifications"] == "Wash before first use"
    assert more_info(sections) == {"SKU:": "000000000000300303", "Pack Size:": "1EA"}
    assert parse_sections("no details here") is None


def test_compose_short_long_and_directions() -> None:
    sections = parse_sections(PAGE)
    assert sections is not None
    short, long_ = compose(sections["Product Details"], sections["Specifications"])
    # first sentence has 11 words (< 12), so the second sentence is added
    assert (
        short
        == "Soft silicone teether with a spinning wooden ring for little hands. Textured surfaces massage sore gums."
    )
    assert long_.endswith("Wash before first use.")
    assert "Suitable from 3 months." in long_


def test_inline_labels_route_ingredients_out_of_the_body() -> None:
    details = (
        "Description: A rich night cream that restores moisture while you sleep, for all skin types.\n"
        "Ingredients: Aqua, Glycerin"
    )
    short, long_ = compose(details)
    assert "Aqua" not in long_ and short.startswith("A rich night cream")


def test_quality_gate() -> None:
    assert usable("Nova Teether Ring") == (False, "too short (name only or a fragment)")
    assert not usable("Delivery Period: 5-7 working days for large items and assembly services.")[0]
    assert not usable("A long enough description of a product that is fine to use here.", mismatched=True)[0]
    assert usable("A long enough description of a product that is fine to use in a submission.")[0]


def test_text_cleaning() -> None:
    assert fix_mojibake("shampoo\xe2\x80\x99s") == "shampoo\u2019s"
    assert clean("Nurture\u2122  baby\xa0wipes 100%%") == "Nurture baby wipes 100%"
    assert trim_words("One two three. Four five six.", 4) == "One two three."
