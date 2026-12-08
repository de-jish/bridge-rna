# Onboarding and clarity (branch `feature/onboarding-clarity`, 2026-12-08)

Joshua's girlfriend found the app confusing on a first visit.
This branch makes a first visit understandable and adds one feature built on a measured result.
It is a test branch: nothing here ships until Joshua has tried it on localhost.

## Diagnosis

- The first screen was a form and an empty table, with no sentence saying what the app is for.
- The 20-slide tour opened by itself and taught every button before the reader knew what a search was for.
- Jargon everywhere: OSDR, ARCHS4, GSM, GSE, cohort, arm, whitened, cosine.
- Results did not explain themselves: every score is about 0.9, and nothing says what a good one is.

## What is built

1. **A welcome card instead of the auto-opening tour** (`bridge_rna/welcome.py`, `assets/welcome.js`).
   A heading and one paragraph on what the app does, then four ways in: see an example, search a spaceflight sample, upload my own counts, explore the map.
   A "Words this tool uses" disclosure defines eight terms (OSDR, ARCHS4 and GEO, match, score, rank, GSE and GSM, cohort, disease labels).
   "Take the full tour" opens the existing tour; the header's button is now "Getting started" and opens the card.
   It opens by itself once on a first visit, under the rules the tour used to follow: after the page draws (on the map, after the first figure), never in an automated browser, never after the reader started clicking, never with storage blocked.
   It uses a new storage key, `bridge-rna-welcome-seen`, so a returning reader who saw the tour sees the card once.
2. **A guided example that runs a real search.**
   "See an example" is a full-page link to `/?q=OSD-714|DRS284033&k=30&example=1`: a mouse soleus from the Rodent Research flight arm of OSD-714.
   Chosen by running it: all 30 matches are skeletal muscle, and the top Earth series is a hindlimb-unloading study.
   The card states only what the sample is; it makes no spaceflight claim (Test 3 in `docs/biology-claims.md` does not support one).
   The table's empty state offers the same link.
3. **Plain-language labels**, with the technical term kept in brackets where a scientist needs it:
   header subtitle "Find Earth experiments that resemble spaceflight samples", "Earth samples (GEO)" and "Spaceflight samples (OSDR)" in the header, "Spaceflight study (OSDR)" and "Spaceflight sample (OSDR)" on the pickers, and the first three tour slides.
4. **"How to read these results"**, a closed disclosure under the results summary, four lines: what a row is, read the pattern not one row, near-tied scores and same-study rows, and that a match is a resemblance to check against its GEO record.
5. **Disease labels among the matches** (`bridge_rna/conditions.py`, `precompute/build_conditions.py`).
   A row under Shared terms counts how many matches carry each disease or control label, how many studies they come from, and how many would be expected from index samples of the same tissue and species.
   Labels are the keyword rules audited for `docs/biology-claims.md` (precision 0.82 to 1.00 for disease, 0.74 to 0.86 for controls), copied verbatim into `bridge_rna/conditions.py`; `tests/test_conditions.py` runs both copies over the round-2 audit sample and requires the same answer for every row.
   The build labels all 940,455 index samples in 54 s and writes `cache/archs4_conditions.parquet` (89 KB, one int8 code per row) and `cache/archs4_conditions_rates.parquet` (10 KB, the rate of each label per tissue and species).
   Counts on the full index: 461,922 unlabelled, 313,572 cultures, 42,617 controls, 70,518 cancer, 19,223 infection, 15,093 metabolic, 8,402 bowel inflammation, 6,574 neurodegeneration, 2,534 fibrosis.
   It is a description, never a test or a per-sample diagnosis: Test 2 measured neighbourhoods, not prediction, so no p-value or "enriched" verdict is shown.
   Cultures are counted as unlabelled rather than shown, because "cell line" is a sample type, not a condition of the subject.
   Without the artifact the row says which command builds it, like every optional artifact.

## Decisions and tradeoffs

- **Welcome card, not a shorter tour.** Onboarding should end in one real result; a slideshow cannot.
- **The example presses the real Search button.** A clientside callback (`welcome.runExample`) waits until the sample dropdown holds the `?q=` sample and the match count holds the `?k=` value, then clicks `#search-button`, so the example exercises exactly the path the reader will use.
  It then removes `example=1` from the address with `history.replaceState`, so a reload shows the result without searching again.
- **The example is a full-page link, not `dcc.Link`.** A client-side change of `url.search` only moves the study dropdown when the study differs, so from a page already on OSD-714 the sample would never be set.
- **`?k=` is read by a callback, not at layout time.** The first attempt read it in the layout, like `layout._initial_study` reads `?q=`, and it never arrived: Dash fetches the layout from `/_dash-layout`, whose request carries no query string.
  `results_view.match_count_from_query_string` answers `url.search`, which `dcc.Location` publishes on mount, and the runner waits for both values, so the two server callbacks can land in either order.
- **Expected counts are conditioned on the matches' own tissue and species mix.** A raw corpus rate would make every muscle result look rich in muscle disease.
  Expected = sum over matches of the rate of that label among all index samples of the match's tissue and species.
- **Counts by samples and by studies.** One study can deposit dozens of similar samples, so the row also says how many studies the labelled matches come from.
- **Labels are descriptions, not filters.** They carry no button affordance (dashed border, help cursor), unlike Shared terms, which write the text filter.
  A label filter would need a table column, which is not built (below).
- **The digest block became a grid**, heads in one column and rows in the next, so Shared terms and Disease labels line up and each starts its own line.

## Not built

- A Condition column in the table: the table's width thresholds are tested and tight, and a column needs a decision about which column gives way.
- Study titles for GEO series: not in the local cache.
- A "what's different" view for comparisons.
- The NASA server needs the two new parquet files staged beside the code, because `deploy/` has no artifact step (as with `archs4_terms.parquet`).

## Verification

- `pytest tests/ -q`: 1,189 passed, 1 skipped (the artifact check, which needs the real cache rather than pytest's fixture corpus; run by hand on the real cache: 940,455 rows, codes 0 to 8, every tissue and species rate sum at most 1).
- `tests/e2e_help_check.py` rewritten for the welcome card: first visit, focus, glossary, the tour from the card, the four ways in, the example at 30 matches with both digest rows, cold `/map`, interaction cancelling, blocked storage, reduced motion, short window and phone.
