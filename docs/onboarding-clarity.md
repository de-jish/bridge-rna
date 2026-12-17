# Onboarding and clarity (branch `feature/onboarding-clarity`, 2026-12-08)

Joshua's girlfriend found the app confusing on a first visit.
This branch makes a first visit understandable and adds one feature built on a measured result.
It is a test branch: nothing here ships until Joshua has tried it on localhost.

## Diagnosis

- The first screen was a form and an empty table, with no sentence saying what the app is for.
- Jargon everywhere: OSDR, ARCHS4, GSM, GSE, cohort, arm, whitened, cosine.
- Results did not explain themselves: every score is about 0.9, and nothing says what a good one is.
- The "i" explanations quoted code with one-letter variables (`expected = m * s / n`) and numbers with no meaning attached ("precision 0.82 to 1.00", "16% against 75%").

## What is built

1. **The original tour, which now resumes where the reader left it** (`assets/guide.js`).
   A first version of this branch replaced the tour's first-visit opening with a welcome card (`bridge_rna/welcome.py`, four ways in and a glossary) and reworded the tour's first three slides.
   Joshua tried it and asked for the old tour back: the card added a screen without adding value.
   The card, its script and its tests were deleted, the tour's slides and first-visit rule were restored as they were, and the header's button is "How it works" again.
   The one change he asked for is position: the tour reopens at the chapter and slide the reader was on, each chapter keeps its own place so switching tabs loses nothing, and the place survives a reload (`localStorage` key `bridge-rna-guide-position`; with storage blocked it lasts as long as the page).
   Esc, the close button and the backdrop keep the place; Done on a chapter's last slide starts that chapter over and lets the page choose the chapter again, because a reader who finished does not want to reopen on the last slide.
   The reopened chapter is the one the reader was on, not the one for the page, because that is what "where I was" means; the page's chapter is one tab away.
2. **A guided example that runs a real search** (`bridge_rna/example.py`, `assets/example.js`).
   The empty match table offers "Or see an example: mouse soleus muscle after spaceflight", a full-page link to `/?q=OSD-714|DRS284033&k=30&example=1`.
   Chosen by running it: all 30 matches are skeletal muscle, and the top Earth series is a hindlimb-unloading study.
   It makes no spaceflight claim (Test 3 in `docs/biology-claims.md` does not support one).
3. **Plain-language labels**, with the technical term kept in brackets where a scientist needs it:
   header subtitle "Find Earth experiments that resemble spaceflight samples", "Earth samples (GEO)" and "Spaceflight samples (OSDR)" in the header, and "Spaceflight study (OSDR)" and "Spaceflight sample (OSDR)" on the pickers.
4. **"How to read these results"**, a closed disclosure under the results summary, four lines: what a row is, read the pattern not one row, near-tied scores and same-study rows, and that a match is a resemblance to check against its GEO record.
5. **Disease labels among the matches** (`bridge_rna/conditions.py`, `precompute/build_conditions.py`).
   A row under Shared terms counts how many matches carry each disease or control label, how many studies they come from, and how many would be expected from index samples of the same tissue and species.
   Labels are the keyword rules audited for `docs/biology-claims.md` (in a hand check of 50 labels per group, 82 to 100% of disease labels and 74 to 86% of control labels were right), copied verbatim into `bridge_rna/conditions.py`; `tests/test_conditions.py` runs both copies over the round-2 audit sample and requires the same answer for every row.
   The build labels all 940,455 index samples in 54 s and writes `cache/archs4_conditions.parquet` (89 KB, one int8 code per row) and `cache/archs4_conditions_rates.parquet` (10 KB, the rate of each label per tissue and species).
   Counts on the full index: 461,922 unlabelled, 313,572 cultures, 42,617 controls, 70,518 cancer, 19,223 infection, 15,093 metabolic, 8,402 bowel inflammation, 6,574 neurodegeneration, 2,534 fibrosis.
   It is a description, never a test or a per-sample diagnosis: Test 2 measured neighbourhoods, not prediction, so no p-value or "enriched" verdict is shown.
   Cultures are counted as unlabelled rather than shown, because "cell line" is a sample type, not a condition of the subject.
   Without the artifact the row says which command builds it, like every optional artifact.
6. **Pressing a disease label filters the table to the matches it counted.**
   Joshua asked to see which studies are the diseased ones; a label said "6 studies" and gave no way to find them.
   A label is now a button like a Shared terms word, and pressing it sets a new **Disease label** filter to that label alone (shown only when some match carries a label), so the filter is visible, Clear filters undoes it, and the CSV records it.
   The Series column and the Series plot then name the studies; the CSV gains a `disease_label` column.
   Each row's label comes from `conditions.row_label`, the same rule `describe` counts by (no index row means no label, culture is set aside), so a filtered table holds exactly the matches the count counted, which `tests/test_conditions.py` and `tests/e2e_results_check.py` both check.
   `describe_all` counts the rows `results.build_results` builds for the table, not the raw hit lists, so the two cannot drift: a boolean or out-of-range index and an unknown stored code are "no label" on both sides.
   **A comparison is counted once, over its merged table.** It was counted per cohort until Codex's review showed the cost: with one shared match, either cohort's button said 2 and its filter showed 3, because the table has no "retrieved by A, shared included" filter for the button to set.
   **A press replaces the selection** rather than adding to it, for the same reason: adding a second label showed more rows than the pressed button said. The dropdown still takes several labels at once.
7. **The "i" explanations were rewritten for a first-time reader**, no longer than before.
   Every number is either explained by what it means or removed: Matching's "64% to 69%" now says what was tested (each known-tissue sample's 10 closest matches from other studies vote on its tissue, averaged over tissues), disease-label precision says it is the share of hand-checked labels that were right, and the cohort entry's replicate-overlap figures were dropped because explaining a Jaccard overlap would cost more than it gives.
   Code excerpts are kept only where a newcomer can read them.
   Where the quoted code used one-letter variables, the source was renamed rather than the excerpt dropped: `bridge_rna/digest.py` (`matched_series`, `matched_with_word`, `reference_with_word`, `reference_series`), `conditions.describe` (`label`) and `cohorts.cohort_query_vector` (`members`, `pooled`), with a comment where a line needed one.
   Excerpts that could not be made readable (the memmap scan, the whitening operator, a bare function signature, regular expressions, the comparison overlap, the upload gene check and the UMAP call) were removed, and the overlap is now said in words.
   Codex checked every remaining number against the code; its corrections were applied (the Shared terms example's ratio, the Network cap per group, what CSV, zoom and the map's explorer actually cover).
   The hover text on Shared terms words and disease labels was rewritten in the same plain words.

## Decisions and tradeoffs

- **The tour is the first-visit surface again, and remembers where you were.** It reads its saved place on every open, not once per page, so a tab opened earlier does not save an older place over a newer one; any open marks it seen, so opening it by hand before the page has drawn does not leave it to open again; and a first visit by an example link (`?example=1`) does not open it over the result the link asked for.

- **The example presses the real Search button.** A clientside callback (`example.runExample`) waits until the sample dropdown holds the `?q=` sample and the match count holds the `?k=` value, then clicks `#search-button`, so the example exercises exactly the path the reader will use.
  It then removes `example=1` from the address with `history.replaceState`, so a reload shows the result without searching again.
- **The example is a full-page link, not `dcc.Link`.** A client-side change of `url.search` only moves the study dropdown when the study differs, so from a page already on OSD-714 the sample would never be set.
- **`?k=` is read by a callback, not at layout time.** The first attempt read it in the layout, like `layout._initial_study` reads `?q=`, and it never arrived: Dash fetches the layout from `/_dash-layout`, whose request carries no query string.
  `results_view.match_count_from_query_string` answers `url.search`, which `dcc.Location` publishes on mount, and the runner waits for both values, so the two server callbacks can land in either order.
- **Expected counts are conditioned on the matches' own tissue and species mix.** A raw corpus rate would make every muscle result look rich in muscle disease.
  Expected = sum over matches of the rate of that label among all index samples of the match's tissue and species.
- **Counts by samples and by studies.** One study can deposit dozens of similar samples, so the row also says how many studies the labelled matches come from.
- **A label filters through a visible filter, not a hidden one.** The first version made labels plain descriptions, because a filter needs each row's label and none was stored.
  Rows now carry it, set in `results_view.derive_results` so `bridge_rna/results.py` still opens no artifact, and the filter sits with the others rather than as a hidden state only the chip knows about.
  A Condition column in the table was still not added: the table's width thresholds are tested and tight.
- **The digest block became a grid**, heads in one column and rows in the next, so Shared terms and Disease labels line up and each starts its own line.

## Not built

- A Condition column in the table (above).
- Study titles for GEO series: not in the local cache.
- A "what's different" view for comparisons.
- The NASA server needs the two new parquet files staged beside the code, because `deploy/` has no artifact step (as with `archs4_terms.parquet`).

## Verification

- `pytest tests/ -q`: 1,177 passed, 1 skipped (the artifact check, which needs the real cache rather than pytest's fixture corpus; run by hand on the real cache: 940,455 rows, codes 0 to 8, every tissue and species rate sum at most 1).
- `tests/e2e_help_check.py`: the original tour checks, plus the place kept per chapter, across a reload and a route change and with storage blocked, Done starting over, the example at 30 matches and at an exact `?k=339`, a first visit by an example link not covered by the tour, a tour opened by hand before the map drew not reopening by itself, and a second tab resuming from the newest place.
- `tests/e2e_results_check.py`: pressing a disease label shows exactly the matches it counted, their Series column names exactly its number of studies, pressing a second label shows only its matches, pressing again or Clear filters brings every match back, and in a comparison one row of labels whose count is what its button shows.
