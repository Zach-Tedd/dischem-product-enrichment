# Why the score stopped at ~0.63 while #1 reached 0.75

**Short answer:** almost all of the ~0.12 gap sits in structured fields — package weight, dimensions,
storage and packaging — whose reference values come from the retailer's internal catalogue. They are
not in the record, not on the pack photos, and not on the archived product pages. Better modelling
cannot recover a measurement that is not printed anywhere.

## 1. Where the points are lost
- Overall score = mean of 10 fields (0.10 each). Probe (`EXPERIMENTS.md`, #9): text 2.30 of 3, structured 4.00 of 7.
- #1 (0.7531) is 1.2 field-points ahead. Even perfect text would add only 0.70, so the leaders must be about a full point ahead on the 7 structured fields.

## 2. Where the reference values come from (14 labelled rows; `scripts/analysis/s0_template_sources.py`)
- 16 of 23 reference dimension values and 5 of 9 weights appear nowhere in the record's text or specification table.
- Only 193 of 1,157 test records have a specification table (vs 43% of the 13,864 unlabelled records).
- How often each field is filled, final file vs reference rows (rows where the field may be predicted):

  | Field | Final file | Reference rows |
  |---|---|---|
  | weight | 26% | 64% |
  | dimensions | 10% | 57% |
  | storage | 22% | 57% |
  | nutrition | 7% | 67% |
  | ingredients | 50% | 90% |
  | variant attributes | 54% | 79% |

  (The 14 reference rows are one rich example per category, so their rates are a ceiling, not a target.)

## 3. Routes tested to fill those fields
| Route | Result | Status |
|---|---|---|
| Copy values from sibling products in the unlabelled data (same brand / product family) | Leave-one-out: dimensions exact 77–81% within a product family, weight 58%; on test, an estimated +0.003 to +0.010 overall at best, weight neutral or harmful (`s2_loo.py`, `s3_test_apply.py`, `s6_expected.py`) | Ruled out by the organisers ("never transfer variant-specific facts") |
| Learn weight/dimensions from catalogue columns (VOLUME, units) | Exact value only 4–10% of the time (`s5_volume_model.py`) | Not useful |
| Default storage line | +0.0043 (v13a) | Disallowed by the 10 Dec ruling |
| Live retailer pages | Bot check for cloud servers; not bypassed. Of three pages checked by hand, one had a full specification list matching its reference; two showed none of their reference values | Not available at scale |
| Archived retailer pages (329 exact-SKU matches) | Descriptions, directions, ingredients, pack size — no weight, dimensions or storage; descriptions added +0.0029 | Used (v15a) |
| Barcode registries, open product databases, other retailers | No licensed source of exact package weight/dimensions for this catalogue; one retailer's published dimensions contradict each other and the reference | Not usable |

## 4. Context from other competitors (public forum)
- Rules-only pipelines reported 0.319 and ~0.42; other free-GPU VLM pipelines 0.594–0.598.
- Several competitors independently concluded that the reference weights and dimensions are warehouse measurements absent from the supplied data; one reported that weights estimated from pack size *lowered* their score.

## 5. What I would do differently
1. Audit where the reference answers come from on day one — the gap was a data-access question, not a modelling one.
2. Measure each field separately early (a probe per field group), not just text vs structured.
3. Ask the organisers about permitted sources in week one, and build the page collector early.
4. Read nutrition panels from pack photos into the nutrition field (24 products whose photos showed a nutrition panel in the OCR text were left empty).
