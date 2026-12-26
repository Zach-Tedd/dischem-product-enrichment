# Data card

## Competition data (not in this repository)
- **Source:** Zindi, *Dis-Chem Product Data Enrichment Challenge* (13 Nov – 14 Dec 2026). The data belongs to Dis-Chem/Zindi and is not redistributed here. Download it from the competition's Data page after joining.
- **Files used and where to put them** (`data/` is git-ignored):

  | File in `data/` | Contents |
  |---|---|
  | `Test_Masked.csv` | 1,157 test product records: name, brand, short/long description, nutrition JSON, specification table (some cells masked), category fields, `do_not_predict_fields` |
  | `SampleSubmission.csv` | row order and columns of a submission |
  | `template_input.csv`, `template.csv` | 14 labelled example records and their reference answers |
  | `unlabelled_data.csv` | 13,864 further records without answers (used only for analysis) |
  | product images (`image_mapping`, `images/`) | about 21,800 pack photos, used by the GPU notebooks |

- **Labels:** the only references are the 14 template rows. Test references are hidden; all scores come from Zindi's scorer.
- **Masking and gaps:** only 193 of 1,157 test records include a specification table (43% of unlabelled records do). On the 14 template rows, 16 of 23 reference dimension values and 5 of 9 weights appear nowhere in the record (see `GAP_ANALYSIS.md`).
- **Personal data:** none (retail product records).

## Archived product pages (collected by `dischem.archive`, not redistributed)
- **Why:** the 10 Dec 2026 ruling allowed the retailer's own website as a source, for the exact product and variant, documented and reproducible.
- **Live site:** dischem.co.za answered requests from cloud servers with a bot check (HTTP 403). It was **not** bypassed.
- **Common Crawl:** tried first; its index timed out repeatedly and held no usable captures of these product pages.
- **Wayback Machine:** its index listed 18,332 archived Dis-Chem product URLs. For each record, candidate URLs share the article id's last three digits and are ranked by product-name overlap; a page is **accepted only if it prints the record's own 18-digit SKU** (this rejected sibling variants such as the "Boy" vs "Girl" version of the same cup).
- **Result:** 329 exact matches (5 of the 14 template rows). First pass 7.4 h under archive rate limits; a targeted second pass of 97 candidates took 20 minutes.
- **Provenance:** each page is stored with its replay URL and capture timestamp (`web.archive.org/web/<timestamp>id_/<url>`), so every value can be re-checked.
- **What pages contain:** a description (Product Details), sometimes usage directions, ingredient lists and pack size. They do **not** contain package weight, dimensions or storage instructions.
- **Use in the final file:** descriptions for the 80 products whose record has no description; 13 pages were rejected by the quality gate (9 name-only, 3 delivery/regulatory notices, 1 page describing a different product).

## Files `make reproduce` expects
`data/Test_Masked.csv`, `data/SampleSubmission.csv`, `data/s1_submission.csv` (the S1 file built by `python -m dischem.pipeline assemble`) and `data/archive_pages_compact.jsonl.gz` (written by `python -m dischem.archive collect`).
