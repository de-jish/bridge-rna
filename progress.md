# Bridge RNA - Progress

Living status log.
Update after each meaningful change so another session can resume without losing context.

This file used to track Bridge Manifold alone.
The two repositories were merged on 2026-07-22 and it now covers the whole product; entries before that date describe the map half.

## 2026-12-22 (a link for every study; branch `feature/study-links`, not shipped)

Joshua asked for a link per OSDR study, so another site's page about a study can open this tool with it loaded: `/?study=OSD-104`.
Two older faults were fixed on the way: Back from the map lost a linked study, and Search pressed just after a study change searched the previous study's sample.
Design, decisions and Codex's review: [`docs/study-links.md`](docs/study-links.md).

## 2026-12-17 (upload searches become jobs; branch `feature/upload-jobs`, not shipped)

Joshua asked for a clear sign that an upload search is still running, and for searches that keep running after the page is closed, at a unique URL, with polling; he suggested Celery and asked for a better design if there was one.
Built instead: a SQLite job table under `.runtime/jobs` and one on-demand consumer process, with no new dependency, no broker and no supervised worker, which the NASA server does not have.
The card shows the stages that actually ran with measured durations, the Matches panel shows a strip where the results will land, and `/?job=<id>` reopens the job from any browser for seven days.
Design, measurements and both Codex reviews with every disposition: [`docs/upload-jobs.md`](docs/upload-jobs.md).

Codex reviewed the built branch (22 findings: 21 fixed, one partly accepted) and then the fixes (five new defects fixed, one finding rejected with its reason in the doc).
The most consequential: a file staged by one Gunicorn worker was refused by the other, which would have failed about half of production submissions; and a consumer that finished quickly held back the launch the next job needed, so that job waited for good if its tab was closed.
Two flaky behaviours found on the way were fixed: the concurrent first-use test of the job store failed about one run in five (WAL was requested on every connection), and the browser suite counted every app's staged files and every consumer on the machine rather than its own.

Validation on `feature/upload-jobs`: 1,254 pytest tests; browser suites `e2e_check.py` 217, `e2e_cohort_check.py` 196, `e2e_results_check.py` 86, `e2e_upload_check.py` 114, `e2e_help_check.py` 45, `e2e_network_style.py` 44, `e2e_cleanup_check.py` 3, all passing.
Not shipped: shipping needs Joshua's go-ahead and `deploy/ship.py`.

Later the same day, walking the flow in the running app for Joshua: a blank template upload was embedded and returned five matches made from nothing, and is now refused as the file loads; two searches of one column were identical rows in the recent list, which now carry depth, scoring and time; and the running card's "usually about 19 s" now says when a search has run past it.
`examples/` gained a 70 KB synthetic upload (all five top matches are eye samples) and the blank template, and its README no longer describes the pre-table interface.
The two status banners lost their side-stripe accent for a full status border.
1,263 pytest tests pass.

## 2026-12-08 (onboarding and disease labels, on a test branch)

Branch `feature/onboarding-clarity`, served on http://127.0.0.1:8050 for Joshua to try; not merged and not shipped.
The 20-slide tour is the first-visit surface again and now reopens at the slide the reader left, per chapter, across reloads and route changes; Done starts that chapter over.
A welcome card that briefly replaced it was removed the same day, because Joshua found it added nothing.
"See an example" in the empty results panel runs OSD-714's soleus at 30 matches through the real Search button.
Header and picker labels are in plain language, and a closed "How to read these results" sits under the summary.
A Disease labels row under Shared terms counts the audited disease and control labels among the matches against the count expected for their own tissue and species (`precompute/build_conditions.py`, two new parquet files in `cache/`).
Each label is a button: pressing it filters the table to exactly the matches it counted, and the Series column then names their studies; the CSV gains a `disease_label` column.
Every "i" explanation was rewritten for a first-time reader: code excerpts kept only where they show the rule, single-letter variables renamed, and every number either says what it means or was dropped.
Codex reviewed the first round; all eight findings were confirmed and fixed (the example's one-shot press, `?k=` rounding, mode switching, unplaced hits, builder alignment, copy).
Found on the way: Dash fetches the layout from `/_dash-layout`, so nothing read from the query string at layout time ever arrives; `?k=` is read by a callback instead.
Shipping it would need the two condition parquets staged beside the code, as with `archs4_terms.parquet`.
Design: `docs/onboarding-clarity.md`.

## 2026-11-24 (Shared terms ships)

Joshua asked for Shared terms (`feature/match-digest`) to ship after testing it locally; the deploy line now carries it, plus five AI-summary and number-box fixes from the same branch.
The text-search experiment is not in it.

Shipping it exposed one gap, fixed before upload.
`ship.py` ships code only, and `cache/archs4_terms.parquet` had never been built in the shipping checkout, so the server would have shown "The GEO word counts are not built on this machine" where the words belong.
It was built (33,215 words over 52,122 series, 0.3 MB) and staged beside the code, the way `cache/whitening.npz` was on 2026-10-28.
The same missing file made `e2e_results_check.py` fail its Shared terms checks on a 30 s locator timeout that never said why; the suite now refuses to start without the artifact and names the command (`cde9716`).

Validation on 3772cd1: 1,171 pytest tests; browser suites `e2e_check.py` 217, `e2e_cohort_check.py` 196, `e2e_results_check.py` 86, `e2e_upload_check.py` 82, `e2e_help_check.py` 45, `e2e_network_style.py` 44, `e2e_cleanup_check.py` 3, all passing.

**Deployed** as `20261124T065645Z-f15abf2e` (commit `3772cd1`; 1 file added, `bridge_rna/digest.py`, 8 changed, nothing removed, no server drift, no dependency changes; preflight passed with 940,455 ARCHS4, 2,108 OSDR, upload/reference cosine 1.00000000), applied over SSH at Joshua's request and confirmed running at 16:52 UTC.
`cache/archs4_terms.parquet` was staged in `.ship/incoming/data-20261124-terms/`, verified by checksum (`ec21242d...e9cf3a`), and copied into `cache/` before the apply; the deployed `digest.available()` reads True.
Gunicorn was started detached with the runbook command (`nohup setsid`, log at `~/fm_viz_new/.runtime/gunicorn.log`); `/` and `/map` answer 200 and `/__release` names the shipment, the observer wrote `.ship/running.json`, and `ship.py confirm` recorded it.
The server checkout was committed and pushed to GitLab as `2e01aba` on `master`, and its working tree is clean.

**The app had been down since 2026-11-10 20:14 UTC.** The 2026-11-10 apply stopped Gunicorn as designed and reported "ready; run the usual Gunicorn command", but nothing started it again, so for two weeks nothing listened on :8000.
Nothing in the code failed; the gap is that the apply deliberately never starts Gunicorn and the shipment was recorded as "Shipped, not yet applied" while its apply had in fact run.
Whether to put Gunicorn under a supervisor (a systemd unit) so a stop is never left unstarted is Joshua's call on the server.

## 2026-11-10 (the 2026-10-21 fixes reach the deploy line)

Four branches from 2026-10-21 held fixes the deployed line lacked: the map framing race (`cc/quirky-dhawan-626f46`), network labels clear of every edge and the inspector disclosure gap (`cc/nifty-lamport-bf8f08`), the map no longer posting hits-store on every zoom (`cc/intelligent-gould-15bb63`), and the test scripts draining the dev server's output (`cc/hungry-cori-9e3447`).
They were cherry-picked onto `feature/retrieval-table` on `ship/fixes-2026-11-10`; features and reverts (`feature/matching-correction`, `feature/result-metadata`, `feature/reviewed-comparisons`) and the text-search experiment were left out.

Carrying them across exposed four things, each fixed with its own commit.
The ship manifest did not list the two runtime files the fixes added (`assets/map-frame.js`, `bridge_rna/network_labels.py`), so a shipment would have left the server without them; `test_the_payload_is_exactly_what_the_app_needs` caught it.
The Reset view help quoted a line the framing fix rewrote.
`e2e_results_check.py`, written after the drain fix, still read the server's output only until start-up.
And the hits-store cuts were written before "the matches are the neighborhood" (2026-10-22), which builds the explorer's rows from the hits: 35 unit tests failed on the merge.
The cuts were re-derived from what the map now reads: a zoom posts six short fields per hit (index, GSM, score, study, tissue, species) and the scoring, never the long GEO text, and the drawer gets both arms' hits in full (`docs/map-overlay-stores.md`, last section).
Measured on a 1,000-match search, a zoom posts 140 KB of retrieval data against the 426 KB payload, and every other map callback at most 774 B.

Validation on 143ba7f: 1,126 pytest tests; browser suites `e2e_check.py` 217, `e2e_cohort_check.py` 196, `e2e_upload_check.py` 82, `e2e_results_check.py` 74, `e2e_help_check.py` 45, `e2e_network_style.py` 44, `e2e_cleanup_check.py` 3, all passing.

**Shipped, not yet applied.** `20261110T170537Z-3ec9d788` (commit `143ba7f`) transferred and read-back verified: 2 files added, 6 changed, nothing removed, no server drift, no dependency changes; preflight passed (940,455 ARCHS4, 2,108 OSDR, upload/reference cosine 1.00000000).
The manifest records `dirty: true` only because the untracked `Bridge_RNA_UAT.xlsx` sits in the shipping checkout; nothing outside the runtime list ships.
On the server: `python3 ~/fm_viz_new/.ship/incoming/20261110T170537Z-3ec9d788/deploy/apply.py apply`, restart Gunicorn, then commit and push to GitLab from the server checkout (this Mac has no GitLab remote).

## 2026-11-04 (UAT workbook simplified; text uploads refused in plain language)

Joshua found the first workbook too complicated.
The ENVVIZ example's four tabs are four different applications, each one self-contained sheet, so `Bridge_RNA_UAT.xlsx` is now one sheet cloned from the example's EDA sheet: the same title band, header fields (plus one for the build), "Enter X for Pass or Fail", the same eight columns and "APPLICATION N:" rows, and 46 short tests in 7 applications.
The Instructions, Summary and Reviewer Notes tabs are gone; the expected results are still the ones established in the 2026-11-02 walk-through.

The defect the first workbook flagged (its test 8.6) is fixed.
A CSV of words passed the header-only check at load time, reached `precompute/embed_upload.py`, and the banner showed the subprocess's traceback line.
`bridge_rna.util.text_counts_reason` is now the one sentence for it, used by the loader (`callbacks._upload_columns`, which reads the first 200 rows, leaves text columns out of the picker and refuses a file with no numeric column, so Embed & search never enables) and by the embed script for the chosen column.
`embed_uploaded_counts` now shows only the script's own `ABORT:` line and never a traceback line; anything unexpected reads "Embedding the uploaded sample failed." with the full error behind Show details.
Four unit tests and an upload browser-suite case pin it.
Codex's review found three real gaps and all three are fixed with tests.
`True`/`False` cells were read as booleans and passed as 1 and 0.
A multi-line cell broke the banner's first line, so the quoted example is now one short line.
And, predating this change, `counts.tsv.gz` was staged as `.gz` and parsed with commas (`callbacks._upload_suffix` keeps `.tsv.gz`; `util.counts_separator` is the one rule, used by the loader and the embed script).
Its fourth point, that the reason runs to two sentences, was rejected: it matches the existing "No sample columns found. Expected ..." message.
**Deployed** as `20261104T231836Z-08e42aba` (commit `3c9e7e9`; 5 runtime files changed, no drift, no dependency changes), applied over SSH at Joshua's request and confirmed running on 2026-11-04; Gunicorn started detached as on 2026-10-23. The deployed loader was checked on the server against the words-only CSV and refused it with the plain sentence. The GitLab commit and push from the server checkout were left to Joshua, because the agent's remote-shell write was blocked.
The repository's 32 standing lint warnings (semicolon statements, `l` as a name, a late import, and an unused re-export in `scoring.py`) were cleared at the same time.

## 2026-11-02 (UAT workbook)

`Bridge_RNA_UAT.xlsx` (repository root, not committed) is the first User Acceptance Testing workbook, modelled on the EDA and RadLab sheets of the ENVVIZ example Joshua's mentor recommended: 61 tests in 10 sections (getting started, single-sample search, matches table, details and links, plots, export and AI summary, cohorts, upload, map, layout), with Instructions, a formula-driven Summary and Reviewer Notes recording how each expected result was established. 47 expected results were copied from the running application in a scripted walk-through on 2026-11-02, 6 from the automated browser suites, 5 from code, and 3 need confirmation. Open items for the mentor: the tester URL (placeholder), whether the AI summary is configured on the test deployment, and test 8.6, where a CSV with text instead of counts produces a raw Python error banner ("ValueError: could not convert string to float") rather than a plain message.

## 2026-10-28 (whitened matching is the default ranking)

**What changed.** Matches are now ranked by whitened similarity by default, with Plain cosine one click away under a new Matching control that drives Sample, Cohort and Upload. The transform is fitted on all 940,455 ARCHS4 rows with the eigenvalue floor at 1e-4 (`precompute/build_whitening.py`, about 30 s, writes the 5.9 MB `cache/whitening.npz`); a scan costs what a cosine scan costs. Every result records the scoring that ran and the transform's id, and every number on screen, in the CSV, on the map and in the AI prompt says which score it is, with the plain cosine kept beside each whitened score. Design: `docs/whitened-matching.md`; the measurement that chose it: `docs/matching-benchmark.md`.

**Why it is the default.** Joshua's rule was that whitened becomes the default only if the cohort gate passes under it. It did, every check over all 204 cohorts: leave-one-out top-5 0.799 against 0.747 for cosine, +0.275 over the structure-free null, +0.041 over the within-study null, knee at k = 5. The benchmark (rerun with the tie fix) holds: per-tissue accuracy 0.694 within ARCHS4 and 0.979 for OSDR queries, against 0.644 and 0.956 for cosine, no tissue down more than 1.1 points.

**Review.** Codex assessed the plan (10 findings) and the build (6 findings); every finding was checked against the code and fixed or answered, recorded in the design doc. The most consequential: the stored row norms must come from exactly the vector the scan multiplies (an eightfold error reduction), the artifact needs a content fingerprint (plus a whole-file hash checked by `deploy/preflight.py` on every apply), a malformed artifact must fall back to cosine rather than stop the view loading, and the gate itself was tightened (check 1b, a knee that never reaches the floor now fails, tolerances derived from each scoring's precision).

**Found along the way.** The browser suite caught a latent inspector crash: select a match, then run a search that does not retrieve it, and the details callback failed on an empty frame. Cosine had happened to retrieve the same match in that suite; whitening did not. Fixed and pinned by a test. Three suites assumed the cosine scale and now test what they meant. A live-embedded upload differs from the precomputed vector by up to 8e-5 per coordinate; the ranking matches exactly, and whitening magnifies the score difference to the fourth decimal.

**Verified.** 1,025 unit tests; browser suites 217, 69, 191, 70, 45, 33 and 3 checks; guide screenshots recaptured.

**Shipped, not yet applied.** Code `20261028T091659Z-d1d53c16` (commit `cefbe4e`) transferred and read-back verified: 1 file added (`bridge_rna/scoring.py`), 30 changed, nothing removed, no server drift, no dependency changes. `cache/whitening.npz` staged separately in `.ship/incoming/data-20261028-whitening/` and verified by a read-only SSH checksum (`1614ca24...d950`), because the SFTP client's read allowlist does not cover cache data. On the server: copy the file into `cache/` first, so the apply's preflight verifies it against the memmap, then apply, restart Gunicorn, and commit and push to GitLab. Jamie's Drive folder already has the file.

## 2026-10-27 (in-app help: "i" explanations and a guided tour)

**"i" explanations.** Thirty-two small "i" buttons across both views, beside the controls, filters, plot switch, inspector, AI summary, map rail and neighborhood explorer. Each opens a short plain explanation and, where it helps, the real lines of code behind the feature with the file they come from. Joshua asked for many so he can prune them; removing one is deleting one `info(...)` call. `tests/test_help.py` requires every quoted block to appear contiguously and in order in the cited file, so an explanation can never show code the app no longer runs. The explanations render once on the shell and `assets/info-popover.js` shows one in a body-level popover, which no scroll container can clip and which never rewrites a Dash node.

**The guided tour.** "How it works" in the header opens a native dialog with two chapters, "Sample to map" (12 slides: sample, search, table, filters, inspector, GEO, plots, cohort, upload, export, map, neighborhood explorer) and "Explore the map" (8). It opens at the chapter for the current page, and once by itself on a first visit, after the page has drawn (on the map, after the first figure). It does not open by itself in an automated browser. The screenshots are real captures made by `tests/guide_screenshots.py`, each spotlighting its feature; they load only when their slide is shown. Rerun the script after any interface change; `docs/guide-screenshots.json` records the commit they show.

**Shipping.** The images ship by exact name (`deploy/common.STATIC_ASSETS`, `deploy/runtime-files.json`), and `deploy/ship.py`'s pre-transfer audit now compares WebP files as bytes; before, replacing a screenshot already on the server would have failed while decoding it as text.

**Found along the way.** The phone header wrapped "Bridge RNA" onto two lines once the guide button joined it; the header now uses a 16 px gutter and 12 px gaps below 640 px. Codex assessed the plan before building and reviewed the result; three of its four findings were fixed and the fourth was already covered (`docs/help-and-guide.md`). A new browser suite, `tests/e2e_help_check.py` (45 checks), caught the tour opening over a cold map a beat before its view mounted; fixed. All seven browser suites pass: 618 checks.

**Shipped, not yet applied.** `20261027T173439Z-3f1ca27d` (commit `4c7ddb1`) was transferred and read-back verified on 2026-10-27; the pre-transfer audit found no server drift, nothing removed and no dependency changes (25 files added: the help and guide code and 20 screenshots; 7 changed). It goes live when `apply.py apply` runs on the server and Gunicorn restarts.

**Disk.** 9.9 GB free, under the 15 GB floor. Nothing safe was left to clear: DerivedData is empty, npm and brew were cleaned, and both iOS DeviceSupport folders (12 GB) match the iPhone's and iPad's current OS versions. A stray `app.py --port 8200` from five days ago is still running and was left alone.

## 2026-10-22, evening (skeleton loading; table fit; vector separation answer)

**Skeleton loading.** The map passed through Dash's bare "Loading..." text and then Plotly's default white axes (-1 to 6) before its figure. The page template now draws a skeleton of the shell while Dash boots (route-aware: navy canvas and key for `/map`, results and inspector panels for `/`), and the map's graph starts on a navy placeholder figure under a skeleton of its badges and key that a clientside callback hides when the real figure lands. Design notes: `docs/design-notes.md#loading-skeletons-2026-10-22`.

**The cohort table glitch.** Reproduced in a cohort comparison: the Tissue category filter's search box drew its magnifier in a bordered block of its own beside a blue-ringed field, because the global focus ring landed on the inner input while the container drew its own border. The box and ring now live on the container. Two more defects found in the same table were fixed: headers wore their columns' cell fonts (mono Score and Series, italic Species), and a comparison ran past its frame at every laptop width (16 px at 1,440, 275 px at 1,181) with Title squeezed to nothing. A container query now hides Species, then Series, then Title, then Tissue category as the frame narrows; the thresholds are recomputed from the stylesheet by a test.

**Deployed** as `20261023T044825Z-19b8eecd` (commit `584d7da`), applied and confirmed running on the NASA server on 2026-10-23 at 05:01 UTC. At Joshua's request the apply ran over SSH and Gunicorn was started detached (`nohup setsid`, his usual command, log at `~/fm_viz_new/.runtime/gunicorn.log`) rather than in his terminal. An earlier transfer attempt, `20261022T140402Z-207d663b`, lost its SFTP connection mid-upload and left a partial staging folder; it must not be applied. The corrected tissue file was already live.

**Vector separation (answered, nothing built).** PR #3's whitening and background removal were only ever scored on top-5 score gap over six single samples; normalized by the score spread, whitening's gap is smaller than the original's for eye and kidney, and 479 of 512 directions sat at the eigenvalue floor. Neither was tested for stability, purity or against a null. Cohort pooling remains the only method measured to separate results (leave-one-out top-5 0.158 to 0.747, against both nulls). Recommendation recorded for Joshua: pool for comparisons, gate any transform on `validate_cohorts.py` plus a tissue-purity null, and attack the 54x cross-corpus batch effect at its source by re-embedding OSDR under ARCHS4's precision.

## 2026-10-22, later (the matches are the neighborhood; table cleanup; tissue survey)

Joshua found the map messy after Fit results: the neighborhood explorer read a separate fixed top-250 prefix, drawn as teal marks under k large white hit rings, so most matches wore two rings and the explorer and the table disagreed in number.
The explorer now is the retrieved matches: the retrieval view stores an availability marker and the map builds the explorer's rows from the stored hits, and matches draw once as small open teal marks (`theme.MATCH_*`) that carry the explorer's click data. The white rings are gone.
He also asked to remove "Merge identical profiles" (duplicates now carry a plain "Same data as GSM..." note) and the Series filter's Hide mode (show only).
The tissue survey branch was merged at his request: 25,931 ARCHS4 samples change bucket and 871,816 (92.7%) are placed. The local `cache/archs4_metadata.parquet` was regenerated offline (previous kept as `archs4_metadata.pre-survey-fix-2026-10-22.parquet`) and the new file was uploaded to the NASA server's `.ship/incoming/data-20261022-archs4-metadata/`, checksum-verified; swapping it into `~/fm_viz_new/cache/` is a user-run step.
A read-only audit of the NASA server found that the 10-22 shipment removed `manifold/preflight.py`, which the server's GitLab checkout still needs for its precompute scripts, and that `ship.json` and `.ship/*.json` are tracked there; the report went to Joshua with exact commands, none run.

Validation: 932 pytest tests; browser suites 217 main, 191 cohort, 59 results, 33 network style, 3 cleanup; the upload suite was not rerun (nothing it exercises changed). README images recaptured.

## 2026-10-22 (review changes: no Similarity plot, cohorts by arm)

Joshua reviewed the results view on `feature/retrieval-table` and asked for three things.

**The Similarity plot is gone**, for single samples and cohorts alike.
The plot switch is Score by rank, Series and Network; the average-linkage and dendrogram code went with it, and `bridge_rna/similarity.py` keeps only the identical-profile grouping that marks table rows.

**Tissue is no longer a chip under Cohort; Spaceflight arm is the only choice.**
He read the definition line: Study + Tissue made 83 cohorts against 70 for Study alone.
Dropping tissue outright would have pooled OSD-457's nine tissues per arm, and OSD-164's liver with spleen, into single queries, so he chose to keep different organs apart.
A pinned, hidden `organ` facet does that.
It is OSDR's raw tissue except for three measured pairs in `cohorts.SAME_ORGAN` (left/right retina, heart/right ventricle, gastrocnemius/quadriceps), whose between-tissue cosine sits inside the within-tissue range.
The shared tissue vocabulary's buckets were tried first and rejected on measurement: they pool temporal bone with mandible (0.85-0.88 between, as far apart as liver and cerebrum) and brown fat with white (0.96).
Comparisons are offered between arms only.
Result: 204 cohorts across 70 studies (median 10, max 38) grouping 2,107 of 2,108 samples.
The full `validate_cohorts.py` sweep passes all six checks: top-5 stability 0.747 against 0.158 for single samples, 4.7x; the size knee is still 5.

Validation: 804 pytest tests, 206 main, 186 cohort and 57 results browser checks, and both README images recaptured.
The other four browser suites were not rerun; nothing they exercise changed.

**He asked whether the log rank axis skews the Score by rank plot.** It did: scores fall almost evenly with rank, and the log axis packed two thirds of the decline into its right third, drawing a plateau and a cliff that are not there.
With his approval Score by rank is now a linear rank axis from 1 to ten times k (at least 50, at most 1,000), and the caption states the score span the fitted y axis covers.

**Shipped to NASA as `20261022T070912Z-2a5536de`** from commit `3ae296a` (clean tree): transferred and read-back verified, not yet applied or confirmed running.
75 files, no dependency changes, no server drift; apply removes `manifold/preflight.py`.
The server's `cache/archs4_metadata.parquet` is never transferred, so it keeps the pre-2026-10-21 tissue labels until it is replaced or regenerated there.

**The ship allowlist was missing the whole results table.** `deploy/runtime-files.json` did not list `results.py`, `results_view.py`, `result_plots.py`, `similarity.py` or `assets/results-table.js`, so a shipment of this branch would have failed to import. They are listed now, and `test_every_app_module_and_asset_is_shipped` fails if a module or asset is ever left off again.

## 2026-10-21 (the map stops posting hits-store per interaction)

On `feature/retrieval-table`. At k=1,000 hits-store is 472 KB per sample and 945 KB for a comparison, and the map took it in six callbacks, so one zoom uploaded about 945 KB (1.9 MB for a comparison) and every tick, Fit results, drawer tab and drawer keystroke uploaded it again.
`manifold.callbacks.derive_map_stores` now reads it once per map visit and writes three payload-shaped or summary cuts; design, measurements and the rejected alternatives (a server cache, which two gunicorn workers rule out; a `Patch` second writer; a packed encoding) are in `docs/map-overlay-stores.md`.
A zoom now uploads about 115 KB for one sample and 230 KB for a comparison, nearly all of it the hits the figure draws, against an 11.2 MB figure response; every other map callback carries about 1 KB.
`tests/test_map_stores.py` (69 tests) proves the map draws byte-identical figures, drawer, rail and frames from the cuts for single, upload, demo, cohort and comparison payloads; `tests/e2e_results_check.py` asserts the browser-side bounds.

## 2026-10-21 (the retrieval result is a ranked table, not a network)

Branch `feature/retrieval-table`, from `main`, pushed to origin and not merged.
Joshua asked for the network chart to be replaced by a table of matches with metadata in the right-hand card, filtering by study and other constraints, and better plots; an interview settled the details, recorded in `docs/retrieval-results.md` with the measurements behind each decision.

Built: a ranked, sortable, paged table of up to 1,000 matches (k now runs 3 to 1,000 on a log slider with an exact box); filters by GEO series (show only or hide), tissue category, species, minimum score and text, all acting on the rows retrieved, with ranks never renumbered; marking and optional merging of identical profiles (cosine distance below 1e-6, measured to separate cross-series re-deposits from same-series replicates); CSV export of exactly the rows in view with `#` provenance lines; and one plot of the same rows from Score by rank (default), Similarity (average-linkage heatmap with dendrogram), Series, and the network capped at 30. Cohort A/B comparisons become one merged table with both ranks and a retrieved-by filter.

Fixed along the way: the cosine scan kept an arbitrary member of an exact score tie at its cut, so the top k depended on scan depth (now tie-exact, 0 mismatches over 7 queries x 4 depths); the sample search wiped the session's results on every return from the map (pre-existing on main); the results view did not repaint after a client-side route change; typing an out-of-range k silently searched with 5. The eye tissue rules were extended with Joshua's approval (eyecup and other eye anatomy to Eye, choroid plexus to Brain, Eye ranked with the organs): 2,934 ARCHS4 samples changed bucket and the local `cache/archs4_metadata.parquet` was regenerated offline, the previous one kept beside it as `archs4_metadata.pre-eye-fix-2026-10-21.parquet`. The NASA server's copy needs the same `fetch_archs4_meta.py --retissue` run there.

Not merged and untouched: PR #2 (Compare tab) and PR #3 (whitening); Joshua does not want either in the final app.

Validation: 802 pytest tests and 554 browser checks (206 map/sample, 184 cohort, 70 upload, 58 results, 33 network style, 3 cleanup). The browser suites were ported in a parallel session. One known flaky check in `e2e_cohort_check.py`, a map-framing race when the evidence drawer closes, reproduces on main and is not addressed here.

The map no longer posts the full hits payload per interaction (see the entry above). Timings in this session were taken on a machine shared with another project's browser tests; a quiet-machine 1,000-deep search measured 0.7 to 1.0 s.

## 2026-10-21 (a framed map holds its frame when the drawer docks)

`tests/e2e_cohort_check.py` 8c, "closing the drawer preserves the explicit frame", failed intermittently on main and on later branches.
Reproduced on the real corpus, OSD-137 comparison: 3 of 4 cycles.
The stored viewport was identical in every cycle; what varied was whether the framed figure or the drawer's resize landed first.
Plotly fits a window to scale-anchored axes by widening one range and writes the widened range back into the layout, so when the figure painted at 1412 px before the drawer narrowed the plot to 1022 px, the docked map kept the full-width range and showed the frame 1.38x further out (0.00162 against 0.001173 units per pixel).
`constrain="domain"` does not cover framed views, because Plotly drops its domain branch for any range zoomed in from the first one.
The check itself compared x spans across that 390 px width change, which at one scale must differ for a height-bound frame, so it passed only on the stale range.

Fix: a framed figure states its window in `layout.meta.viewport` and uses `constrain="range"`, and the new `assets/map-frame.js` holds the frame centred at the scale it was first fitted at, never smaller than containing it needs.
It corrects a resize with one relayout and hands `Plotly.react` the held window when the server restates the frame, so a drawer close paints once.
Off-scale paints on a width-bound close went from 3 of 5 to 0 of 9.

A second defect surfaced while forcing the race: `_viewport_from_relayout` read dcc.Graph's `{"autosize": true}` resize event as "whole map", so after any scroll-zoom Fit results framed the map and the dock erased the frame (3 of 3 on unmodified main).
A resize now reads as unchanged.

A third, found by `e2e_check.py` once those were fixed and also pre-existing (3 of 8 on unmodified main): Reset view after a fast scroll-zoom left the map zoomed under an unframed store, because `uirevision="keep"` kept the GUI zoom when the reset restated the same `autorange: true` the zoom had started from. Each 2-D axis now carries its own `uirevision` from `callbacks.axis_revision`, renamed exactly when a frame is released on purpose; 10 of 10 resets held.

Two `e2e_check.py` checks compared spans across a change of canvas geometry, the same flaw as 8c: reopening Fit results is now compared with the first docked view rather than the closed one, and a scroll-zoom is judged by units per pixel, because a zoomed frame now fills the canvas where the whole map is letterboxed.

Section 8c now checks scale, centre, containment and an untouched `viewport-store`, forces both orders of the race by holding one callback response, and covers zoom-then-fit.
Two readouts in sections 2 and 3, and the arm re-tick in 8b, read the page a fixed pause after the click that changes it and judged the previous state on a loaded machine; they now wait for the state.

The late-run stalls had a cause of their own. `e2e_cohort_check.py` and `e2e_check.py` start the app with its output piped, read the pipe only until "serving on", and never again. The dev server logs every request there, so a few hundred callbacks in, the roughly 64 KB pipe was full, the server blocked writing a log line, and every later request hung: a page that never loaded, a search that timed out, always late and most often in a second `--loops` pass. Both now drain the pipe on a thread and still print anything that is not a request line. `e2e_upload_check.py`, `screenshots.py` and `screenshot_readme.py` start their server the same way and were left for a follow-up.
Design and rejected alternatives: `docs/design-notes.md`, "a framed map held its frame only when the race went its way".

Validation on the final tree, real corpus: 513 pytest tests; `e2e_check.py` 205 of 205; `e2e_cohort_check.py --loops 3` 549 of 549 (183 per pass, three consecutive passes against one server). `e2e_upload_check.py`, `e2e_network_style.py` and `e2e_cleanup_check.py` were not rerun; nothing they exercise changed.

## 2026-10-21 (network labels clear of every edge; inspector disclosure gap)

Retrieval network labels sat centered above every node, so edges struck through the query's name and most accessions: 9 crossings in the README's OSD-100 search at 1440 px, measured per glyph in the browser.
The query's name now sits on its left and each study's accession on its right, where no edge ever runs.
Each hit's label is chosen by `bridge_rna/network_labels.place`, which scores six candidate spots in pixels against every edge, marker and placed label on each canvas size the view produces, and never accepts a spot the hit's own edges cross.
Labels are DM Mono and carry a solid canvas-colored knockout, so where a crowded result leaves no clear spot a neighbor's edge passes behind the text instead of through it.
At k = 5 no edge touches any label at 1680, 1440 or 1024 px; on every size and k the query, study labels and each label's own edges are clear.
Design, measurements and rejected alternatives: `docs/design-notes.md#network-labels`.

Found on the way and fixed before commit: fitting the axes exactly to the nodes made the outermost markers half-clickable, because Plotly hit-tests only inside the plot area. Autorange is kept, the placer models it to within 1.5 px, and a test pins it.

The inspector's "GEO summary" / "Overall design" disclosures drew "▸GEO summary" with no gap: the marker was `content: "▸ "` on an inline-block, whose trailing space is trimmed. It is now the rail's rotated chevron with a flex gap, and its transform transition finally animates.

Node positions, edges, the 3 px edge width, node sizes, hover and click data, scores and ranks are unchanged.

Validation: 525 pytest tests (17 new); `e2e_network_style.py` 42 checks (11 new: per-glyph label/edge contact at 1440, 1280 and 390 px, the knockout, and the disclosure gap); `e2e_check.py` passes; README retrieval capture passes all three of its checks.
`tests/screenshot_readme.py` on main still waits for upper-case inspector titles that the HDS rebrand removed; the fix is on `cc/hungry-cori-9e3447` (b4841c5) and was borrowed uncommitted to take the before/after captures.

## 2026-10-21 (the self-starting browser scripts drain their server's output)

`tests/e2e_upload_check.py`, `tests/screenshots.py` and `tests/screenshot_readme.py` started `app.py` with its output on a pipe and read it only until "serving on".
The dev server logs every request to that pipe, which holds about 64 KB, so a few hundred callbacks into a run it blocked writing a log line and every later request hung.
They now call `drain_server_output(server)` from the new shared `tests/server_output.py` right after the announcement, the same fix branch `cc/quirky-dhawan-626f46` applied to `e2e_check.py` and `e2e_cohort_check.py` as local copies.
The shared helper also strips ANSI color codes before matching a request line: Werkzeug colors every non-200 request (a 304 arrives as `"\x1b[36mGET ...`), so the original regex printed every cached asset.
`tests/test_server_output.py` reproduces the block with a stand-in server that writes 400 KB, and asserts it finishes only when drained.
Once that branch merges, its two local copies should be replaced by the import.

`screenshot_readme.py` was also broken on main, for an unrelated reason: it waited for the inspector to read `/PUBLICATION|STUDY CONTEXT/`, and the HDS rebrand (5fe9101) set `.details-section-title` to `text-transform: none`, so `innerText` reads "Study context" and the wait timed out every run.
It now matches a line that is exactly one of those titles, case-blind, so the OSDR "Publication title" row cannot satisfy it early.

## 2026-09-19 (NASA Human Design System)

Merged `prototype/hds-exploration` into main. The interface now resolves every chrome color through NASA's Human Design System: `assets/00-hds-tokens.css` is HDS's generated token file, `assets/00-tokens.css` maps the app's semantic names onto it, and `manifold/theme.py` mirrors the resolved values for Plotly. Carbon-05 canvas, white panels, black header with a carbon-70 rule, NASA blue `#1c67e3` as the accent, `#d83933` for the one primary query action. Public Sans, Inter and DM Mono are vendored under `assets/fonts/` with their licenses and named in `deploy/common.STATIC_ASSETS` so the ship path carries them.

The dark navy plot canvas, the eleven-hue categorical palette and every scientific mark inside the plot are unchanged. No retrieval, pooling, preprocessing, ranking or projection calculation changed.

Merge resolution: the branch's `deploy/` files were taken over main's, since each is main's code plus the asset support the rebrand needs, and the branch's `.lavish/` screenshots (107 files) were dropped so the ignore rule added earlier survives. CLAUDE.md's Visual language section and REFERENCE.md section 9 described the pre-rebrand chrome and were rewritten against the shipped tokens, with the old palette kept as marked history.

Validation: 508 pytest tests and 487 browser checks pass on the merged tree (205 map/sample, 178 cohort, 70 upload, 31 network style, 3 cleanup), with no console errors in any suite.

Two browser suites were failing before this merge and were fixed, neither caused by it. `e2e_network_style.py` selected a Color by option by counting arrow presses from whatever held focus; Dash 4 renders each option as its own checkbox input, so an arrow key moves DOM focus without moving a selection cursor, and the screenshot taken just above re-settled focus inside the open menu - it re-selected the value already set and timed out on every run. It now focuses the named option and presses Enter, which is the same keyboard assertion and is deterministic. `e2e_cleanup_check.py` asserted the neighborhood overview contains "GEO studies", one of the three statistic cards removed on 2026-09-08, and still defaulted to port 8050. Both take a `--url`/`--port` and start no server of their own, which is why they went unrun while the two self-starting suites stayed green. Contrast recomputed from the stylesheet: text-muted 7.09:1 on a panel, text-primary 16.54:1 on the canvas, accent-text 10.04:1, white on `--action-primary` 4.61:1. NASA brand red `#f64137` is 3.67:1 and is never used to carry a white label.

Open: the single-query star is `#d83933` in the retrieval network and `#0bab9f` on the map, and a comparison draws cohort A teal in both. The red was a requested adaptation; the divergence is recorded in `manifold/theme.py` rather than reconciled.

## 2026-09-08 (map badges follow the current view)

Removed the evidence-neighborhood and retrieval/comparison badges from the plot header, where they repeated the explorer and map key. Renamed the OSDR badge to “OSDR shown”. The server supplies initial counts; assets/map-counts.js refines both corpus counts against Plotly’s final visible 2-D axes after plotting, zoom, pan, framing and resize. Plotly can expand the requested frame, so counting only the server viewport under-reported visible OSDR samples. Corpus tags on base traces exclude retrieval/evidence highlights from the counts. The 3-D counts describe the loaded layers, as before; they do not measure camera occlusion.

All OSDR traces and their metadata remain intact. Retrieval/evidence overlays, their key, missing-location details, selection, scientific calculations and projections are unchanged. A regression test checks whole-view, partial-view and zero counts and byte-identical figure JSON before and after viewport counting.

Validation: all 491 pytest tests, 205 map/sample browser checks and 176 cohort browser checks pass. Browser verification independently counts visible OSDR centers after Fit results; manual zoom/reset checks update both badges, reset restores 940,455 ARCHS4 and 2,108 OSDR, and PNG export succeeds. Taste/impeccable review preserves the existing desktop and narrow visual language.

Shipment `20260908T185007Z-6bcec075` includes both neighborhood cleanups and the view-aware corpus counts. Production-lock preflight passed. SFTP dropped during read-back after upload; reconnecting verified all 52 runtime files plus the manifest against the validated bundle, and recorded the transfer receipt. Staged under `/home/ubuntu/fm_viz_new/.ship/incoming/20260908T185007Z-6bcec075`; user-run apply and Gunicorn startup remain pending.

## 2026-09-08 (simplify the neighborhood explorer)

Removed the three overview statistic cards (GEO studies, samples in the top three studies, and median cosine), the tissue/species coverage counts, the requested/returned-depth header line, and the ranking disclaimer footer at the user's request. Deleted their presentation formatting, callback output, and orphan CSS. The overview retains its summary sentence, tissue/species compositions, and leading studies; tab counts, study/sample search and focus, source links, and unavailable-result explanations remain accessible.

This is presentation cleanup only. The exact 250-neighbor payload, summary calculations, metadata, scoring, ranking, grouping, and projection algorithms are unchanged. Ranking still uses cosine similarity in 512 dimensions; projected map positions do not determine rank.

Validation: 490 pytest tests, 202 map/sample browser checks, 176 cohort browser checks, and 70 upload browser checks pass. Reviewed the rendered overview at desktop and narrow widths with taste and impeccable; the browser suite checks responsive geometry down to 320 px. A real map PNG download succeeded. The design detector reported only the existing coverage-bar width transition outside this change.

## 2026-09-05 (show both compared cohorts in the inspector)

Comparison searches now open both Cohort A and Cohort B definitions in the right inspector, stacked in the same order as the query roles. Each retains its own name, sample count, source link, membership and exclusions. Selecting a hit or study keeps both cohort summaries above the selected metadata; native disclosures allow either definition to be opened from the keyboard. Single-cohort and sample inspection are unchanged. No retrieval, ranking, membership, or metadata semantics changed.

Validated with focused application/cohort unit coverage, real-data cohort browser checks including both visible definitions, match inspection, keyboard access and narrow layouts, plus taste/impeccable final review.

## 2026-09-05 (remove redundant controls and cohort cards)

A second independent language and simulated researcher review consolidated the map's two result actions into one: Fit results in 2-D, View results in 3-D. The latter opens the same exact-cosine evidence panel without changing the camera. Closing returns focus to the same button in either dimension.

Removed unconsumed Box Select and Lasso Select tools from Retrieve. Flattened cohort count cards into inline summaries, removed the Result stability feature entirely at the user's explicit request and moved executed member lists into a disclosure. The retired panel, callback, payload, diagnostic vectors, measurement helpers, and styles are gone. Pooled scoring retains numerical compatibility via inert matrix padding, since a naive single-vector scan reorders near ties. Removed the query inspector's duplicate study-ID row. The map link now says View results on map, avoiding a summed A/B hit count that can double-count shared samples.

No preprocessing, embeddings, scoring, grouping, ranking, projection coordinates, metadata joins, or research data changed. See `docs/interface-simplification.md` for rationale and verification.

## 2026-09-02 (the map can inspect the exact retrieval neighborhood)

The map now distinguishes three things that used to collapse into one picture: the OSDR query, the 3–30 hits the reader requested, and a fixed **250-sample evidence neighborhood** from the original 512-dimensional cosine ranking.
The retrieval layer retains both ranked prefixes from one ARCHS4 memmap scan; cached samples, uploads and pooled cohorts all carry the same JSON-safe neighborhood shape, while a comparison carries one independent top-250 set per arm.
`bridge_rna/neighborhoods.py` owns deterministic summaries, complete study grouping and rank-ordered sample search without importing Dash or Plotly.

On the map, **Explore neighborhood** opens or reopens a named drawer without moving the viewport, while **Frame the retrieval** keeps its explicit 2-D frame and opens that same drawer.
The drawer provides Overview, Studies and Samples tabs; selecting any of the 65 studies or 250 samples in the verified result adds a reversible focus mark without changing the retrieval.
One uniform teal open trace carries the wider evidence behind the requested white hit rings, and closing the drawer removes only the evidence/focus layers.
The footer states the boundary the marks depend on: nearest in 512-D is not everything inside the visible projection.

**Real browser verification.** A cached OSDR query for `Mmus_C57-6J_EYE_FLT_Rep1_M23` produced exactly one `512-D evidence neighbor` trace with 250 marks and a complete `Samples 250` list; exact GSM search narrowed it to one row and the leading study focus drew 17 marks.
Explore preserved the UMAP x range exactly on first open and reopen; Frame narrowed it; Explore remained available and produced one `scatter3d` evidence trace in 3-D.
A permanent OSD-137 comparison path switches from `Liver · Basal Control` to `Liver · Ground Control`: both arms have their own distinct 250-row evidence result (157 shared), the requested-hit traces remain unchanged, and the search callback still runs only once.

At 1440 and 1024 px the 390 px drawer docked beside the canvas; at 768 and 320 px it became a bounded bottom sheet.
All four layouts kept Close, tabs and search inside the drawer, kept the Plotly modebar clear and had no horizontal page overflow.
Keyboard verification uses real Tab/Shift+Tab traversal and keyboard activation to cover Explore, the focused drawer heading, Close, all three radio tabs, the named searchbox, and named button roles for study/sample rows. A second activation of the focused study clears it without another retrieval; Close returns actual browser focus to Explore or Frame, with Explore as the 3-D fallback when Frame is hidden.
Fresh final restored-code timings on the real artifacts were **2.0 s to the first interactive full-corpus frame** and **0.47 s from the first Explore click to the rendered evidence trace**. The earlier task-6 comparison run recorded a 2.29 s two-arm scan.
Screenshots are outside the tree at `/tmp/bridge-rna-task6-e2e/10-neighborhood-{320,768,1024,1440}.png` and `11-neighborhood-comparison.png`; the shipped README map image was not changed.

**Two real browser defects, both fixed with focused regressions.** Docking first changed the UMAP x range because Plotly's equal-scale axes handled the narrower canvas by constraining ranges; Cartesian axes now use `constrain="domain"` so the axis domains, not the data window, absorb the resize.
The remaining small shift came from restating `autorange` during a neighborhood-only figure update; `viewport_axes(..., preserve=True)` now leaves unframed axes untouched for open, arm and focus updates while explicit reset/projection changes still request autorange.

**Task 6 files.** `tests/e2e_check.py` carries the single-query browser assertions and optional system-Chrome path; `tests/e2e_cohort_check.py` now carries the permanent comparison-arm assertions and the same optional browser path; `manifold/theme.py`, `manifold/callbacks.py` and `tests/test_app.py` carry the two reproduced viewport corrections and regressions; `README.md`, `docs/design-notes.md` and this log carry the user/design/verification record.

**Final restored-code verification.** 482 pytest passed and 1 real-counts availability test skipped in 14.45 s; 201 primary and 179 cohort/comparison real-browser checks passed against the read-only artifact cache, with zero console errors, failed requests or HTTP errors. The drawer reported `5 requested hits · 250 returned · exact top-250 cosine neighborhood in 512-D` for the primary retrieval and independently for both comparison arms.
Chrome DevTools Axi 0.1.29 could launch an isolated system-Chrome page but its wrapper did not pass the `pageId` required by the installed MCP backend to snapshot/evaluate it, so DOM, accessibility, network and console assertions were completed in an isolated Playwright system-Chrome context instead.
Every temporary server was terminated after its run.

---

## 2026-08-13 (the box asks about studies, and one control frames and unframes on the rail)

Two simplifications asked for together, plus one real defect the second one exposed.

**The find box takes studies only.** `GSE…` and `OSD-###` resolve; the two sample grammars - `GSM…`, and an OSDR sample by its full `<study>|<name>` key or its bare name - are gone. The question a reader brings to a 942,563-point map is "where did this experiment land", not "where is replicate 3": one glyph in a million is a dot, and its siblings are a neighbourhood with a shape. The two removed grammars also carried most of `find.py`'s weight for the least of its value - a second suggestion ranker with its own substring rule and its own ranking buckets, the GSM half of the accession index, and a 39-character identifier nobody types correctly twice. `find.py` is 565 lines to 437.

Clicking an OSDR diamond still selects that one sample, now through `find.osdr_sample` rather than `find.find`. A mark on screen is an unambiguous reference to one point; the box is not, and the two entry points no longer pretend otherwise. `find.describe` is untouched and a series of one still renders that sample's full GEO record.

The label is **Find a study**, the placeholder is `GSE143281 or OSD-100` (144 px in a 215 px field, measured in the browser), and the `shape` sentence names the two grammars it now takes.

**One bug found by the narrowing.** `_gse_suggestions` appended a row before checking the limit, so `limit=0` returned one suggestion. It was unreachable while the GSM path handled the zero case with a slice; it stopped being unreachable the moment that path went.

**Reset view moved from the plot to the rail.** It sat on the badge strip on the argument that a control's qualifier belongs with the thing it qualifies, and the viewport belongs to the plot. That argument is true and it still split one feature across two surfaces: the button that framed the map was on the rail and the button that unframed it was most of a screen away, so the pair could not be read as a pair. It is now a `View` group at the foot of the rail, shown only while the map is framed. There is still exactly one of it - framing a find, framing a retrieval and a plain scroll-zoom are the same state by the time they reach `viewport-store`.

**And that move exposed a real defect in the combobox, which is the interesting part.** Enter with no active row falls through to Dash's `n_submit` and commits a search - and used to leave the completions for that same query hanging open underneath. The suggestion list is inline and the whole lower rail sits below it, so the next mousedown outside the find group closed it and retracted **57 px** between press and release. The two landed on different elements and the browser dispatched no `click` at all. Measured in the browser: mousedown at y=897.75, mouseup at y=840.25, zero click events on the button, while `element.click()` from the console worked perfectly. "Reset view" is the first control below the box that a reader reaches while the box still has focus, so moving it there is what made a long-standing layout-shift bug fatal instead of merely annoying.

Two fixes, both structural. Enter now closes the list either way - a committed search has no pending completion to offer. And the outside-dismiss moved from `mousedown` to `click`, so the reflow happens after the event has been delivered and the control the reader aimed at still gets it.

**Docs.** Three design-notes sections - "Finding a sample on the map", "Completing an identifier", "One reset for every framing" - became one, `#finding-a-study-on-the-map`, with the sample-grammar material cut rather than reworded and the surviving measurements kept. The contents table lost two rows; `CLAUDE.md`, `README.md` and `IMPLEMENTATION.md` follow. design-notes.md is 1789 lines to 1715.

**Tests.** 399 pytest (from 401) and 363 browser checks, all green: `e2e_check.py` 129, `e2e_upload_check.py` 70, `e2e_cohort_check.py` 164. `test_find.py` lost the four-grammar tests and gained `test_the_box_takes_studies_and_not_samples`, `test_a_clicked_diamond_still_selects_its_own_sample` and `test_a_study_prefix_offers_only_studies`. The e2e find section now asserts a series marks its samples *and* that a GSM is refused as a shape.

The upload suite failed once on "no console errors (2 seen)" and passed clean on a rerun; treated as a flake, not investigated further.

---

## 2026-08-13 (point-selection merged to main, pushed, and hosted locally)

`point-selection` went to `main` as a fast-forward, nine commits, no conflicts and no merge commit, and `main` is pushed to `origin` at `14698a1`.
The gate before the merge was the full unit suite: 401 passed in 29.08 s.

The local host was already occupied.
A stale `app.py` from the *system* Python 3.11, not the venv, held port 8050 and was serving pre-merge code, so it was stopped and replaced by `.venv/bin/python app.py`.
Worth remembering as a failure mode: the port being busy looks like the app is up, and it is, but it is the wrong build, and nothing on screen says so.

Hosting was then verified in a browser against the running server rather than by reading the diff, and the whole merged feature was exercised end to end.
Fifteen checks pass: both routes paint their own view, the map draws its WebGL canvas and badges the real corpus (`ARCHS4 live: 940,455`, `OSDR: 2,108`), the find box completes `GSM4256` to ten well-formed rows, choosing one resolves to `GSM4256019 · 1 sample.`, `liver` still yields no completions, "Frame it" moves the viewport and "Reset view" returns it to `autorange`, header navigation returns to the retrieval view, and the console is clean.

Two things about that verification are worth recording, because both cost a cycle and both will recur.

**`curl` cannot check which view the router painted.**
`serve_layout` keys off `flask.request.path`, and the path on the layout fetch is `/_dash-layout`, never `/` or `/map`, so both routes return the same 29,343-byte default layout to a command-line probe while the browser is served correctly.
The HTML shell is identical for both routes by design too.
A route check has to be a browser check.

**Every failure in the first three smoke runs was an invented selector, not a defect.**
`.bm-find-suggestion`, `.bm-find-status` and `#find-frame` do not exist; the real ones are `.bm-suggest-row`, `#find-status` and `#frame-find`.
`page.fill` also does not drive this control, because the suggestions are built from real keystrokes, which is exactly why `tests/e2e_check.py` uses `page.type(..., delay=...)`.
And Plotly writes its computed autorange back into `layout.xaxis.range`, so a populated range is not evidence of a moved viewport; `layout.xaxis.autorange` is the property that answers "did finding something move the map", and it is `True` before "Frame it" and `True` again after "Reset view".
Read the selector out of the source before asserting on it, and prefer the property the existing suite asserts.

## 2026-08-12 (two color-bys, a completing find box, and one reset for every framing)

Five changes, worked as a dependency graph rather than five patches, because three of them meet in the same place: the find box's control group, the `viewport-store` that framing writes, and the rail copy around both.

**The nine OSDR-only color-bys are gone.** Flight vs Ground, Spaceflight arm, Strain, Sex, Genotype, Study, Habitat, Mission duration, Diet. Each colored 2,108 of 942,563 points - 0.2% - scattered through a corpus whose structure is set by the 940,455 they sit among, so none of them separated anything. `data._flight_status`, the derived column it wrote, and the `_osdr_field` resolver factory went with them. `colorby.REGISTRY` is Tissue and Species, and with the GEO join present both color all 942,563 points.

*The coverage machinery stays, and that is the interesting part.* It exists for partial fields and now looks over-built for a two-entry registry - except that **Tissue is an OSDR-only field on a machine that never fetched `cache/archs4_metadata.parquet`**, which is the state a fresh clone starts in. Every degraded path is still reachable there, and is now reachable *only* there: the "OSDR only" scope note, the amber partial bar, `GROUP_OSDR`, and the renderer's faint context cloud, which is invariant 5. So the four tests that asserted invariant 5 through `flight_status` assert it through degraded Tissue instead - a stronger test, since a real user reaches that state and nobody was reaching a spaceflight-arm coloring.

*One fixture consequence, found by a failing test rather than by inspection.* The fixture's only field that could overflow the eleven-slot palette was Study. With it gone, fixture Tissue spanned seven buckets and nothing anywhere in the corpus could overflow a legend. `ARCHS4_SOURCES` now holds eighteen raw strings canonicalizing to eighteen distinct buckets, three per synthetic cluster, so Tissue overflows there the way it does on the real corpus (39 buckets, eleven slots) and cluster/tissue correlation is preserved.

*Verified in the browser:* two options offered, none of the nine present, and both survivors drawing 942,563 glyphs with a correct non-stale legend across UMAP x t-SNE x PCA, cycling projection and coloring repeatedly. Nothing can restore a removed mode - there is no persistence, no color-by in the URL, and `colorby.get()` already falls back for an unknown key.

**The find box completes an identifier as it is typed.** A bounded 196 px scrollable listbox with real combobox semantics: `role="combobox"` / `aria-autocomplete` / `aria-controls` / `aria-expanded` / `aria-activedescendant` over `role="option"` rows, driven by mouse, touch and keyboard (Up/Down with wrap, Enter, Escape, scroll-active-into-view, click-outside). Design: `docs/design-notes.md#finding-a-study-on-the-map`.

*The rule that shaped it:* every suggestion is a prefix of one of the four grammars `find()` already resolves, so this could not become the free-text search the module deliberately refused. "liver" produces no list and still points at the Tissue color-by. `find.suggest()` opens no embedding and imports no Dash; 20 unit tests against the fixture corpus, including the contract that **every suggested value resolves through `find()`**.

*Three defects, all found in the browser, none by the unit suite.* (1) `debounce=False` gives per-keystroke values but makes Enter mean only `n_submit`, so the commit had to be named outright or every letter would rebuild a 942,563-point figure. (2) A pattern-matching `ALL` input fires when its family is **re-rendered**, which for the suggestion rows is once per keystroke - read as "no identifier, use the box", it ran a real search per letter. (3) The one that mattered: **Dash discards the response to a request a newer request for the same callback supersedes**, so a keystroke's no-op overtook the Enter the server had already answered correctly, and *the first find of every session was silently lost*. Fixed structurally - the family's input moved to `choose_suggestion`, which publishes a `find-chosen` store, and `find-store` is written by a callback with no per-keystroke input at all. `test_nothing_that_changes_per_keystroke_can_reach_the_search` asserts the property, not the symptom.

*Diagnosis note for the next session:* (3) was invisible from the outside - the server log showed the correct commit, the browser showed nothing. Instrumenting `resolve_find` to dump `ctx.triggered` was what identified it, after four wrong hypotheses (value-propagation race, page settle time, `fill` vs `type`, first-index-build latency). Two of those four were real but harmless and are recorded in the design notes so they are not re-litigated: `page.fill` + immediate `press("Enter")` commits stale text at a 0 ms gap and is correct from 5 ms up, which no keyboard can reach.

*Row layout was measured, not chosen.* Side by side on a 268 px rail, `GSM5028824` beside `GSE165242 · Embryo / stem cell` ellipsed the accession to `GSM502…`; weighting the shrink towards the detail did not fix it (any shrink at all truncates a 78 px label) and `flex-shrink: 0` spent the detail down to `OSD-100 · l…`. Stacked, both are whole at 1680/1280/1100/860/600/393 px for ~11 px per row.

**One control undoes every framing.** The first question was whether study framing and retrieval framing share state: they do, completely - both write `viewport-store`, which one callback owns, as does a plain scroll-zoom. So one **Reset view** chip, on the plot rather than the rail because it qualifies the viewport, shown only while framed, hidden in 3-D where the camera ignores axis ranges.

*The part that would have failed silently:* `uirevision="keep"` preserves the reader's zoom unless the incoming figure *changes* the attribute, so omitting the range key is not the same instruction as autoranging. `callbacks.viewport_axes` says `autorange` outright. Measured: 60.17 → 1.13 → 60.17 (UMAP), 116,882 → 1.46 → 116,882 (t-SNE), 2.22 → 0.51 → 2.22 (PCA). Verified frame → reset → re-frame for study/series/single-GSM finds in all three projections, for a scroll zoom, and for all four retrieval paths (sample, cohort, comparison, upload), with the query, the marks, both cohorts' members and every hit surviving each reset.

**Copy.** The three mode hints under Sample/Cohort/Upload are gone (each restated its own tab above a panel that answers the same question with real controls); the rail's standing "Hover a hit for its rank…" paragraph is gone (the fact is in every hit's hover, where the reader meets it); the trailing "…drawn where they sit in the space" clause is gone (it narrated the picture already on screen); and "ARCHS4 point budget" is now **"Number of ARCHS4 points"** - the rail's last piece of implementation vocabulary, on a control whose pills already read 100k / 250k / 500k / All. All five are pinned in `REMOVED_COPY`. The component id stays `budget`. The find placeholder was also tightened, because it had been clipping mid-word at "sample na…" since the control shipped.

**Tests.** 401 pytest (from 387) and 363 browser checks (from 297): `e2e_check.py` 71 → 129, `e2e_cohort_check.py` 156 → 164, upload unchanged. The map suite's OSDR-only context section became a removal check plus a full projection x coloring sweep; the cohort suite's "no colored category on screen" state is now reached by unticking both layers, which is a stronger version of the same case since the retrieval overlay is drawn outside the layer toggles. `tests/screenshots.py` swapped its now-unreachable coverage frame for the autocomplete and the framed-plus-reset view.

**Open threads.** None blocking. The `page.fill`-plus-instant-Enter race is one event-loop tick inside `dcc.Input` and is not reachable from a keyboard; closing it would mean either `debounce=True` (which forecloses suggestions) or poking React internals from the asset, and neither is worth it. If Dash ever flushes the pending value on Enter regardless of `debounce`, it disappears on its own.

## 2026-08-11 (find a sample on the map, and eight design docs become one)

**The map draws 942,563 glyphs and had no way to ask about a specific one.**
`manifold/find.py` resolves an identifier to the points it names - a GEO sample, a GEO series, an OSDR study, or an OSDR sample by full key or bare name - and the matches are marked with a white X, with a button offering to frame them.
It opens no embedding, builds no figure and imports nothing from Dash, so all 35 of its unit tests run against the fixture corpus.
Design, every measurement and the rejected alternatives: `docs/design-notes.md#finding-a-study-on-the-map`.

**The plan went through a design review before any of it was built, and the review changed four things.**
Each of the four was then verified against the real corpus rather than taken on the reviewer's word.

*The premise was false.* GSM and GSE resolve only through `cache/archs4_metadata.parquet`, which is **optional** - a fresh clone starts without it - so on such a machine 940,455 of 942,563 points are unfindable. The first draft had no coverage state and no fix hint. `find.searchable()` now reads `data.archs4_metadata_available` itself, and the message is `colorby.ARCHS4_META_HINT`, the same sentence the color-by uses, so the two controls that depend on that artifact cannot send a user after two different commands.

*Framing was broken twice over.* `_frame_for`'s pad is `max(span * 0.6, 0.35)`, tuned for a retrieval's handful of neighbouring points. Measured on the real corpus, **OSD-457's 192 samples framed to 1.22x the corpus width and GSE228590's 8,764 to 1.03x**, so a "frame" zoomed the user *out*; typical sets are unaffected at 0.02x and 0.06x. `_clamped_to_corpus` fixes it for both callers (after: 1.00x and 0.87x). And auto-framing was reversing a decision `_frame_for`'s own docstring had already made - framing is offered as an action, never done automatically - which matters more here than there, because the map's 20 nearest points overlap the true cosine top-20 by a **median of 0**, so zooming someone into their sample's surroundings invites reading them as related. It is a button now, hidden in 3-D, and a structural test asserts `find-store` is not an Input of the viewport callback.

*The index build would have crashed.* "A prefix plus digits" is false for **839 rows**, whose `series_id` is empty - the samples present in the release-matched v2.5 metadata and absent from the v2.latest the API serves. `int(s[3:])` raises on them. They are filtered before parsing, and `tests/fixture_corpus.py` now blanks every 53rd series so this path is no longer tested against only the easy half of its input.

*Uncapped marks contradicted the repo's own precedent.* A series can be 8,764 samples. The cap is 500 and it states what it dropped in three places, following `RETRIEVAL_MAX_NUMERALS` and `COMPARISON_MAX_LABELS`.

**Two of my own measurements were wrong and are corrected in place.** An index build quoted at "90 ms" was the integer parse alone, excluding the string materialization that is most of the cost; a later "5,963 ms" was taken with `tracemalloc` running, which inflates allocation-heavy code several-fold. The honest figure is **460 ms once, then about 0.8 ms a lookup**, and the parse is ~200 ms whether written as a regex, a slice or a Python loop.

**The click probe was specified and cut, and the reason is now a test.** The ARCHS4 cloud emits no click event at all, because `hoverinfo="skip"` suppresses click picking as well as hover; enabling hover to recover it costs a measured **median 240 ms per mouse move** at full corpus. A DOM-listener route does work - `p2d` round-trips at 0.004 px and the server resolves the nearest drawn point in 0.5-0.9 ms - but a click at full-corpus zoom has **758 drawn points within 3 px**, so it cannot honestly mean "this sample". `test_archs4_cloud_carries_no_hover_or_customdata` now carries the 240 ms measurement, so a future "fix" fails there. The record half shipped anyway through the find box: looking a GSM up renders exactly the GEO record a click would have shown.

**One panel, two ways in.** Clicking an OSDR diamond and finding a sample ask the same question, so `picked-group` serves both and a click is turned into a find. `picked-group`'s children are callback output now, because an OSDR sample offers an in-app `dcc.Link` and a GEO sample an external `<a>` - a `dcc.Link` pointing off-site hands its href to Dash's router, which tries to resolve `ncbi.nlm.nih.gov` as an application route. A click on empty cloud leaves the panel alone rather than wiping what was just searched for.

**Docs: eight files became one.** `docs/design-notes.md` holds every design decision that needed more than a code comment, keyed by topic, with the twenty cross-document references turned into anchors. Nothing was dropped - every measurement and every rejected alternative survives - and 15 files were repointed. The eight originals are deleted; `docs/` is now one markdown file and the two README images.

**Tests.** 387 pytest (up from 346) and 297 browser checks (up from 277: `e2e_check.py` goes 51 to 71, the other two suites unchanged and re-run). Both README screenshots recaptured, since the rail gained a control, and both still report no clipped panel and 0.000% ink in the outer 3 px. Verified at 1680, 900, 620 and 393 px with no overflow and no page errors. pyflakes is clean across the repo for the first time - six unused imports, a dead local and a placeholder-free f-string, all pre-existing but one.

## 2026-08-11 (the README screenshots, recaptured and measured instead of framed)

Both images in `README.md` were replaced, and the harness that produces them is now committed as `tests/screenshot_readme.py`. Design doc, measurements and rejected alternatives: [`docs/design-notes.md`](docs/design-notes.md#readme-screenshots).

**The retrieval screenshot was cut off, and it had been since 2026-07-22.**
The inspector ended mid-record, so the top hit's publication, journal and DOI were not in the frame, and the network's lowest node was sliced by the bottom edge.
Measured on the real app at the viewport that capture used, 1680x1010: `#details-panel` was hiding **410 px** and `.sidebar` **26 px**.
That 410 px is the same number in the comment at `assets/retrieve.css:21-28` and in the 2026-07-26 entry below. The CSS was fixed then and is still correct; the image simply predated the fix and was never retaken.

**A fixed viewport cannot be right for either view, which is the transferable part.**
Both are fixed-height instruments that scroll internally, so a window shorter than the content does not produce a scrollable page, it produces a silently clipped one, and nothing in the capture output says so.
`fit_viewport` now grows the window until no scroll container reports overflow, re-measuring after each step because a taller window changes what the panels lay out. Retrieval settles at **1680x1444**, the map at **1680x1010**.
The check has to ignore anything under 40 px: `.visually-hidden` and Dash's checkbox wrappers are 1x1 clipped boxes by design and would otherwise report overflow forever.

**A figure running off its canvas is a second failure mode, and the DOM cannot see it.**
A Plotly canvas is exactly as big as its container whether or not the drawing fits. The first map recapture proved it: a 3-D camera dollied in with two wheel events reported no overflow anywhere while the cloud and the bottom row of tick numerals ran off the edge.
So the figure is measured as pixels - re-rendered through `Plotly.toImage`, which excludes the floating key and badges, with the paper colour read from the image's own corner so it works on navy and on white. Ink in the outer 3 px is the hard failure; the outer 14 px is the margin the framing aims for.

**The 3-D camera is now searched, not gestured.** A wheel step is a fixed fraction of the current distance, so a loop of wheel events cannot ask for a specific framing or be repeated after a resize. `eye` is set outright, and the distance chosen is the one with the most ink on the canvas among those leaving the band clean: **2.20**, at 5.44% fill, against 5.94% at 2.05 which touches the edge.
The *direction* is deliberately not searched. Three candidates at three canvas heights scored within 0.01% of each other, which is noise, and noise picking the camera angle means the frame changes shape between runs. It is fixed at `(0.68, 0.68, 0.28)` as a stated compositional choice.
Canvas height was searched too and does not earn its cost: 1010 px to 1450 px moves fill 5.44% to 5.83%, because what limits the frame is the sprawl of the x and y tick numerals along the bottom.

**Only what a user could do.** The camera is a user action; `scene.domain`, axis visibility and marker sizes are not, so none were touched. Cropping and CSS `zoom` were rejected for the same reason - a screenshot that reframes the app by editing the figure is no longer a screenshot of the app.

Both frames now report 0.000% ink in the outer band and no clipped panel, and the script exits non-zero if that stops being true, so a layout change that breaks the images fails the capture instead of shipping a cut one.
The new frames also show a year of UI the old ones predated: the t-SNE pill and the projection-parameter readout, the Sample/Cohort/Upload mode tabs, the map key's corpus-shape footer, and the OSDR diamonds in 3-D that `render.py` used to discard.

One incidental find, left alone deliberately: clicking the option a Dash 4 dropdown already holds leaves the Radix popover open rather than closing it, so the next click lands on the overlay. `choose()` skips the interaction when the trigger already reads right and presses Escape if the popover survives. Worth knowing in the browser suites.

## 2026-08-11 (production-readiness pass: the map becomes responsive, and the app becomes operable by keyboard)

A whole-repository pass ahead of integration into a NASA-managed site.
Baseline first: 335 pytest and 276 browser checks all passed before anything changed, so everything below is a defect found by looking rather than by a failing test.
The suites end at **346 pytest** (11 new, all pinning something that was broken) and **277 browser checks** (one more than the 276 it started with).

**The map had no responsive behaviour at all, and at phone width it was not usable.**
`map.css` carried zero media queries, and the two fixed widths in it are what turned that from tight into broken: a 268 px rail plus a 228 px floating key is 496 px of furniture, so on a 393 px iPhone the plot was a 125 px strip and the key sat *on top of* the rail, covering the projection pills and half the Layers group.
Measured on the running app, both views.
Below 900 px the columns now stack and the document scrolls, which is the answer the retrieval view already had at 1180 px; the plot takes `68vh` with a 420 px floor, and below 620 px the key narrows to 184 px and caps its height.
The stacked rail lays its groups out in CSS **columns**, not a grid: the groups are wildly unequal in height ("Your retrieval" is three paragraphs and a button, "Dimensions" is two pills) and a grid row is as tall as its tallest cell, which left about 250 px of empty rail under the short ones on an iPad. Columns balance; `break-inside: avoid` keeps a group whole.

**Three defects fell out of doing that, and two of them were not about width.**

*The key's rows compressed instead of the list scrolling.* A column flex item shrinks below its content height by default, so once `.bm-legend` hit its own max-height the rows crushed into each other and the counts lost their descenders - `overflow-y: auto` had nothing to act on because there was never any overflow. Fixed with `flex: none` on `.bm-legend-item` and `.bm-key-row`. Reproduced at 393 px; the same would happen on a desktop with enough categories drawn.

*The map's graph never re-laid-out when its container changed size.* `dcc.Graph` for the map set no `responsive: True` - the retrieval view's always had - so Plotly kept the geometry it was first laid out with and drew a quadrant of the corpus into the whole canvas after any resize, breakpoint crossing or phone rotation.

*`.panel-header` centred its dot against the whole title block*, so the dot drifted downward as the subtitle wrapped; on a phone the canvas subtitle wraps to three lines and the dot sat beside the second one. `flex-start` plus a 7 px offset puts it on the title's first line where it belongs.

**Three of the map's six controls could not be reached by keyboard at all.**
`.bm-seg .dash-options-list-option-wrapper { display: none }` hid the radio input that carries the state - and `display: none` takes an element out of the tab order and out of the accessibility tree as well as out of the picture, so Projection, Dimensions and the ARCHS4 point budget were mouse-only.
The giveaway was already in the file: a `:focus-within` rule on the option label that could never fire.
The input is now clipped rather than removed, and arrowing through Projection changes the projection - verified end to end.
The legend's filter field was the one element in either view a keyboard walk could land on with nothing to show for it (`outline: none` with no replacement); it has a ring drawn for the dark canvas now.

**Every control was announced by its own value and not by its name.**
Dash 4 renders a Dropdown as a button whose `aria-labelledby` points at the span holding its value, and a Slider as a Radix thumb with no name at all, so "OSDR study: OSD-100" reached a screen reader as "OSD-100, button".
Neither is fixable with `for`, because neither renders a labelable element.
Both views wrap each control in `role="group"` with `aria-labelledby` on the heading that already names it - `bridge_rna.layout._labelled` and `manifold.layout._group`, twelve controls between them, no visual change.
The map also gained the landmarks it never had: the rail is an `<aside>` with a hidden `<h2>`, the plot is a `<main>`. Before this the map was a `div` inside a `div` with one heading on the whole page.

**Both text tiers below `--text-primary` failed WCAG AA, and one of them was already documented as failing.**
`--text-muted` measured **2.90:1** on white and carried every rail label, kicker, hint, slider mark and dropdown placeholder - so the smallest type in the app was also the least legible - while `--accent` at **3.76:1** carried the primary button's white label and every blue link and tab.
`map.css` had recorded that exact finding and fixed it for one class.
`--text-muted` is now `#616e80`, chosen so its *worst* ground clears the bar (4.53:1 on the error tint, 5.18:1 on white), and a second blue `--accent-text: #1663dd` runs wherever the accent carries or grounds text, set by the tightest ground it lands on - the accent tint the mode tabs and facet chips sit in, 4.83:1.
`--accent` itself is untouched, so every border, fill, focus ring and Plotly mark keeps the identity hue; `--accent-hover` moved a step darker to keep the ramp monotonic.
Measured before and after on the running app: **20-25 failing text runs per screen, down to zero.**
The brand tile is the one deliberate exception, under WCAG 1.4.3's logotype clause, and the stylesheet says so.
`test_every_text_token_clears_wcag_aa_on_every_surface` pins all of it, and `test_theme_matches_the_bridge_rna_tokens` was widened from 6 tokens to 19 because `theme.py`'s mirror had already gone stale on `TEXT_MUTED`.

**Two encodings said things the data does not support.**
The retrieval network sized each hit node by `16 + (score - min(score)) * 20` - a second encoding of the quantity the edge width already carries, on a different scale, keyed nowhere, and the exact min-max rescale `_edge_width` exists to avoid. Over the 0.0016 spread these scores actually have it varied the diameter by three hundredths of a pixel, so it looked like a constant while claiming to be a measurement. Constant now: one quantity, one channel, and that channel is in the key.
The hit inspector printed NCBI's `gpl` field raw, so "Platform 21103" - a number that matches no GEO record. `geo._accession` normalizes it the way the `gse` field beside it was already being normalized, and refuses to decorate anything that is not a bare accession.

**The comparison network named none of its hits.** The single-query network labels every one; a comparison put the accessions in a tooltip only, so on paper or in a screenshot - which is where that figure ends up - it carried no identities at all. They are drawn up to 20 nodes and dropped above it, because the two arms share one vertical rhythm and 2*k labels collide at k=30. Same rule, and the same reason, as the map's `RETRIEVAL_MAX_NUMERALS`.

**Cleanup, all of it traced first.**
`build_bar_figure` was defined, never called, never imported, never tested and named in no document - and it drew similarity on a Plotly-autoranged axis, so it was a truncated-axis chart waiting to be revived. Deleted.
`biopython` moved out of `requirements.txt`, where it was described as pinned to what the app was verified against: the app never imports it, it is reached only by `demo_osdr_top5.py --biopython-metadata`, and it was not installed in the venv every measurement in this repository was taken on.
`requirements-dev.txt` is new because the README told you to run pytest and Playwright and nothing in the repository would install either.
`MEETING_QA.md` is deleted; the upload cap and the "no metadata is collected" fact were the only things in it that lived nowhere else, and both are now in [`docs/design-notes.md`](docs/design-notes.md#file-ingestion).
`tests/check_join.py` was the one file that *looked* dead and is not - it is the honesty gate on the arithmetic the whole merged app rests on - so it is now named in the README beside the other two science gates.
`IMPLEMENTATION.md` and `REFERENCE.md` are retitled off "Bridge Manifold", a name the product has not used since the merge and which was still in their titles, in module docstrings, and in a user-visible `SystemExit` message.

**Two defects the verification pass itself turned up, both in the gates rather than in the product.**

*`tests/check_join.py` did its work, printed "EVERY POINT ADDRESSES THE CORRECT SAMPLE", and then never exited.* Sampled at the hang, the main thread sits in `__cxa_finalize_ranges` -> `arrow::internal::ThreadPool::~ThreadPool` -> `Shutdown` -> `condition_variable::wait`: PyArrow's static thread pool deadlocking against its own workers during interpreter teardown. It is intermittent - the same script had exited cleanly twice earlier the same day - which is worse than reliable, because a gate that usually returns and occasionally wedges is one nobody can put in a pipeline. It flushes and `os._exit`s now; three consecutive runs return in about a second. This was found only because the gate was promoted into the README and therefore actually run in sequence with everything else.

*One of the 50 browser checks was measuring the network and reporting it as a layout defect.* "the inspector scrolls its own overflow instead" depended on the opened hit's GEO record being long enough to overspill the panel by itself - but that record is fetched live from NCBI inside the callback and the fetch fails closed, so a rate-limited run produced a short record, no overflow, and a red line about a layout invariant that was never at risk. The check now appends a 2,000 px filler to force the condition the invariant is about, asserts the panel scrolls *and* that the page still does not grow, then removes it. Deterministic, and it tests one more thing than it did before, so the suite is 51 rather than 50.

*And a third that only became reachable because of the keyboard fix.* Dash spends its `--Dash-Fill-Interactive-Strong` token on *text* as well as on fills: it paints an option's label with it on `:hover` and `:focus-within`, at a specificity of (0,3,1) - `:not(:has(input[disabled]))` is worth more than it looks - so it outranks whatever either view writes for its own controls. That token pointed at `--accent`, so the moment a keyboard user put focus inside the Projection pill its label went back to 3.76:1. The `:focus-within` half had been unreachable for as long as the radio was `display: none`, which is why the fix and the defect arrived together. One line now points the token at `--accent-text` and every Dash control is covered at once. It took a pixel read of the screenshot to find: three audit runs reported it, the browser agreed with them, and a direct probe of a freshly loaded page did not - because the state depends on where focus happens to be.

*And one the pass introduced and the screenshots caught.* Scoping the retrieval view's text-input rule to the inner `<input>` also, briefly, styled the map's legend filter: `dash-input` is Dash's class and it is on every `dcc.Input` container, so a rule written for the sidebar reached a field sitting on the navy canvas and turned it into a white box with dark text. No assertion saw it; the iPhone screenshot did. It is scoped to `.sidebar` now and `test_the_retrieval_input_rules_cannot_reach_the_map` keeps it there.

**Not changed, deliberately.** An unknown path still renders the retrieval view with a 200; that is standard for a single-page app and no workflow is broken by it. The Google Fonts CDN stays, per the call made at the start of this pass - worth knowing that it is the *only* source of console errors in the whole audit, two 404s from `fonts.gstatic.com` for an Inter woff2, with the fallback stack rendering fine. The categorical palette was not touched: it is CVD-validated and its slot order is the mechanism.

## 2026-08-06 (the two arms of a comparison get an even split, and the clipping under it is fixed)

**The two cohort sections of the stability panel are now even columns with their rows aligned.**
Asked whether they could be "split evenly UI wise", and the answer turned out to be that they were not merely uneven, they were unequal: cohort A rendered complete and cohort B's last row was clipped by the panel's own fold at **every** viewport measured on the real app - 7.8 px at 1680x1050, 9.9 px at 1600x1000, 14.2 px at 1440x900, 65.6 px at 1280x800.
The row that went was "Moves it most", which names the animal whose absence moves the result furthest and is the only actionable line in the block.
The two blocks were also unequal before any clipping, 148.3 px against 160.7 px, and the details panel below was being given 264 px for 506 px of content while the panel above held 447 px to say two numbers.

Side by side the panel holds **354 px where it held 456**, nothing is clipped at any viewport, the two arms are equal by construction, and **0.89 sits on the same baseline as 0.94** instead of 160 px below it - which is the comparison the panel exists to support, and which previously cost the reader a memory hop.
The details panel gained about 100 px at every size.

**The alignment is `subgrid` with rows addressed by class, never by child order.**
Either of the last two rows can be missing from either arm, so counting children would let cohort B's flag land in the row holding cohort A's member name.
The tracks are `minmax(0, 1fr)` rather than `1fr`, which floors at min-content: sample keys run to 39 characters in mono across the corpus and any unbreakable run would push one column wider than its twin.

**Making the panel shorter was not sufficient, and the residue named a real bug.**
With the columns in place the panel still lost 3-11 px, enough to cut descenders off a sample key's last line.
The cause was `.details-panel { flex: 1 20 auto }`: with a content basis that panel asks for the ~506 px it measures - a height it will never get and does not need, since it scrolls by design - so every layout pass began in overflow and gave it back off *both* panels in proportion. `flex-shrink: 20` made the details panel's share large; it never made the stability panel's share zero.
It is now `flex: 1 1 0` and claims the leftovers instead, so there is no overflow to divide, and the degradation path falls out of the same rule rather than a tuned constant.

**"differs by *facet*" moved to the panel header**, because it describes the pair rather than either arm and hanging it under B's letter started B's name a line below A's.
**"Moves it most" is now always drawn**, saying "every member equally" when no member moves it further than another, because an absent row and a clipped row look identical on screen and a clipped row on that exact line is what this change fixed.
The low-stability flag stays deliberately unequalized: a counterpart badge for a healthy arm is the grade `R̄` was deleted for being.

**The guard that should have caught this had a 20 px hole in it.**
The shipped check compared the last block's bottom against `bounding_box()`, which is the *border* box, so a block could run through the panel's own 20 px bottom padding and stop 1 px short of the border - at 1600x1000 the block ended 9.9 px below the content box and 10.1 px above the border box, satisfied by exactly the margin that hid the failure. It never compared `scrollHeight` to `clientHeight` either.
It now measures the content box and the scroll box, and asserts the two arms share a top, a height, and a baseline for their numbers.

**The flex fix regressed every width below 1180 px, and an adversarial review of the working tree is what found it.**
`flex: 1 1 0` is right in the desktop column, whose height is fixed, and wrong the moment the app grid collapses to one column and the inspector's height comes from its contents instead - because a zero-basis item contributes nothing to that height.
So the column sized itself to the other two panels and pinned the details panel to its 120 px floor, hiding **372 px at 900 px wide and 388 px at 390 px**, where with a content basis it had stood at its full 491 px and let the page scroll.
Measured both ways against the running app before writing the fix, which is `flex: 1 1 auto` and `overflow: visible` inside the existing `@media (max-width: 1180px)` block, beside the two rules already there that lift the caps on the stability and AI panels for exactly the same reason.
Every desktop measurement of the even split was clean while this was broken, which is the lesson: a flex basis is a claim about which axis is constrained, and changing one is only correct for the breakpoints where that claim holds.

**Two smaller things came out of the same review.**
At 320 px of page width the "moves it most" label and its score stop fitting on one line in a 121 px column, and cohort A's score sat against cohort B's label; `.stability-weakest-label` is `flex: 0 1 auto` with `min-width: 0` now, so it wraps identically in both columns and the even split survives 320 px without a breakpoint that would have stacked the arms on a phone.
And the 12.4 px by which the two blocks used to differ was **not** the `differs by` phrase, which costs nothing: it is +13.0 px of separator box on the second block, -15.94 px from cohort A's sentence wrapping where B's did not, and +15.28 px from cohort B's key wrapping where A's did not.
Two content terms that nearly cancelled by luck, over one structural offset - so the old layout was metastable rather than stably asymmetric, and the gap moved from one search to the next. [`docs/design-notes.md`](docs/design-notes.md#stability-panel-even-split) carries the decomposition; the first draft of that document got it wrong and is corrected.

**Five dead CSS rules went with it**, all orphaned by earlier deletions rather than by this change: `.cohort-stat + .cohort-stat`, `.cohort-stat-head`, `.cohort-stat-label` and `.cohort-stat-value` dressed the two-stat card whose second stat was `R̄`, removed on 2026-08-05, and `.cohort-flag-body` was orphaned when the caution became one line.
`test_app.py`'s stylesheet check could not see any of them: it filters to `bm-` and `app-` prefixes.

**Tests.** 335 pytest (up 5) and 156 cohort browser checks (up 10). All 50 main and 70 upload checks re-run unchanged, because `.details-panel` is shared.
`test_every_row_the_pair_grid_places_has_a_rule_that_places_it` is the one worth keeping in mind: it reads the stylesheet and fails if a direct child of an arm has no `grid-row`, because such a row lands in an implicit track the other column does not have and shears the two apart. Verified by injecting a fifth row and watching it fail, then removing it.
The browser suite now re-measures the panel at 900, 390 and 320 px, which is the regression above turned into a check.
Ten payload shapes were also rendered through the shipping `build_stability_panel` and measured in Chromium at 1700 px and 390 px - both arms named, one arm without a weakest member, neither, one flagged, both flagged, the corpus's longest key in both columns, long labels at top-k 50, a zero baseline, and a lone cohort with and without a named member - every one with equal widths, equal heights, aligned names, aligned numbers, no horizontal overflow.
The layout was chosen by a design workflow that specified three candidates in full and judged them on information design, doctrine fidelity and implementation risk; all three judges ranked this one first. Its measurements and the rejected alternatives: [`docs/design-notes.md`](docs/design-notes.md#stability-panel-even-split).

## 2026-08-06 (result stability is measured on the query that ran, not looked up)

**The rail's confidence number is gone, and the honest version replaced it on the right.**
`cohorts.STABILITY_BY_K` was a bucketed curve of leave-one-out top-5 agreement against cohort size, measured offline over all 212 cohorts, and it was quoted on the cohort card the moment a cohort was selected.
Every number in it was real and the label was accurate, and it still misled, because a population average printed beside one cohort's name is read as a property of that cohort.
The sd column was the tell: at 0.18 within the 5-9 bucket, "0.72" covers real cohorts measuring 0.316 and 0.849.
Measured on the live app, OSD-137's two 6-animal liver arms score **0.59** and **0.64**, and the curve told both of them 0.72.

What replaced it is the same statistic, computed during the search over this cohort's own leave-one-out pools, **at the depth the slider is on** rather than at a fixed 5.
Beside it, measured the same way in the same pass, is what one of those animals alone would have agreed with another, which is what replaced the fixed `SINGLE_SAMPLE_STABILITY = 0.16` and is what makes the headline readable.
The member whose absence moves the list furthest is named, because that is the per-member half of a mean and it points at an animal.

**It cost one memmap pass, which is the whole reason it is affordable.**
`retrieval._topk_cosine_matrix` is now the single implementation of the cosine scan in the repository: `_topk_cosine_from_memmap` is a one-row wrapper over it, and `validate_cohorts.py`'s `QueryBatch` had its own near-identical copy deleted in favour of calling it with a progress hook.
Measured against the real 963 MB memmap: 0.44 s for 1 query vector, 0.50 s at 11, 1.00 s at 77, which is the worst case a 38-animal cohort can produce.
The read and the float16 normalization dominate; the queries are nearly free.
Verified before the swap that the fused scan reproduces the old standalone scan exactly - identical top-30 in order, max score difference 0.0 - and the full validator run afterwards returns the same science numbers as before (0.738 / 0.161 / 4.6x, all six checks passing over all 212 cohorts).

**Two things about where it sits are load-bearing.**
A measured number cannot live under the picker, because it does not exist until the query runs: putting it there would mean either a memmap pass per dropdown change or the previous cohort's figure under the current cohort's name, which is worse than the curve was.
And the panel sits *above* the inspector rather than inside it, so clicking a hit does not scroll away the number describing the whole result.
A comparison gets one block per arm, because an overlap of 0.25 between two arms at 0.86 is a different finding from 0.25 between one at 0.86 and one at 0.31.

**What survives.**
`LOW_N_THRESHOLD` is still 5 and still comes from that curve, because "how large should a cohort be" is the question a population average can answer honestly, and the picker is the one place where size is all that is known.
`validate_cohorts.py` check 5 still measures the curve and now fails if the knee moves - but only on a **full** sweep. A first attempt failed the build on a `--cohorts 40` run whose knee landed at 10, from buckets standing on one cohort each, which is exactly the noise the bucketing exists to survive.
`STABILITY_FLOOR = 0.70` is that same 0.70, applied to the measurement instead of to size standing in for it, and it is what turns the amber flag on.

**Fitting two measurements on screen took three goes, and the browser check is what caught it.**
The first panel labelled every block "RESULT STABILITY", restated the full definition under each number, and added a three-line amber caution: fine for one cohort, and on a comparison the two blocks wanted 644 px inside a panel that had 389, so cohort B's whole measurement sat below the fold. A second measurement nobody can see is a second measurement nobody made.
Fixed by saying the shared parts once in the heading and subtitle, cutting the caution to one line, and giving `.details-panel` `flex-shrink: 20` against the stability panel's 1 - with equal factors the two split the overflow and the panel that mattered lost 165 px it needed.
The check that found it reads both bounding boxes after a two-arm search and asserts the second block ends inside the panel; it failed twice more while the fix was tuned, which is the whole argument for asserting on geometry rather than on presence.

**One real bug came out of an adversarial review of the diff** (10 findings survived refutation out of 39, and most of the rest were stale doc prose).
`StabilityMeasurement.gain` guards only a baseline of exactly zero, but the panel printed the baseline at two decimals, so a cohort whose members share almost nothing alone read "one alone agrees with another 0.00 of the time, a 340.0x gain" - a sentence that contradicts itself. `panels._share` prints three decimals below 0.005 instead of suppressing the ratio, because a near-zero baseline is exactly the case where the gain is most worth stating.
The review also caught that `REFERENCE.md`'s per-file test table had been stale independently of this work: it listed `test_app.py` at 63 against an actual 76 and summed to 290 while its own headline said 307. Regenerated from `--collect-only`.

**Tests.** 330 pytest (up 23) and 146 cohort browser checks (up 22), plus a `--loops` flag on `e2e_cohort_check.py` that reruns the whole suite against one warm server.
Two passes were run and produced byte-identical measurements, which is what a state-carried-between-runs bug would have broken.
The load-bearing unit test is the one that scores every leave-one-out pool the slow and obvious way, one scan each, and requires the fused path to agree.
One finding worth keeping: a batch of queries and a single query agree to about 1.3e-07 rather than bit for bit, because one is a BLAS matrix-matrix product and the other a matrix-vector product. That is a couple of float32 ulps, and it is the same effect check 1 of the validator documents.
Design, measurements and rejected alternatives: [`docs/design-notes.md`](docs/design-notes.md#live-stability).

**Hosted on 8050 and checked against the running instance rather than against a suite.**
The port was already occupied by a server from 01:10 that morning, serving pre-change code and looking perfectly healthy - the second time that has happened, and the reason last session's entry says a green e2e proves the code works rather than that the hosted process runs it.
It was replaced and the new instance verified directly: the rail card states the pooled size and nothing else, no stability panel exists before a search, and one appears after it with a measured 0.59 on a 2.4 s query.

**One upload browser check was failing, and the bug was in the assertion rather than in the app.**
`e2e_upload_check.py` asserted that after its server is SIGTERMed the next run reaps the abandoned staging directory and **none is left**. Two directories existed at that point, and the second belonged to a live PID, so the reaper skipped it and the check failed.
Twice I concluded it reproduced "in isolation" and twice I was wrong: `pytest tests/ -q` was running alongside, and two upload tests call `_stage_upload`, so the suite holds a staging directory of its own for as long as it runs. Watching the temp directory and printing each new one's owner named the culprit in one line - `Python -m pytest tests/ -q`. Run genuinely alone, all 39 checks passed.
So the reaper was doing exactly what it documents: a live owner's directory must survive, because PID reuse can only make a dead directory look alive and delay cleanup by one run, and must never let one process delete another's staged file.
The check now asserts the guarantee instead of a proxy for it - every directory whose owner is *gone* is reaped, and none whose owner is gone survives - and it names each directory, its PID and whether that PID lives, because "reaped 1, 1 left" was not a diagnosis. Verified by running the upload suite with pytest looping against it throughout, which is what used to break it.
The transferable lesson is the cheap one: "I ran it in isolation" is a claim to check, not to assert. Both times the confounding process was one I had started myself in the same message.

## 2026-08-06 (merged to main, hosted locally, and the meeting Q&A corrected)

No new features. This session integrated the branch below, stood the app up, and fixed a document that had gone false.

**`map-key-and-cohort-copy` merged into `main` and pushed**, as merge commit `c9b79c4`.
The branch was exactly one commit ahead of `main` and `main` was not ahead of it, so there was nothing to reconcile.
307 tests passed on the branch and 307 passed again on the merged tree, which is the run that counts.
All 242 browser checks pass on the merged code as well: 50 in `e2e_check.py`, 124 in `e2e_cohort_check.py`, 68 in `e2e_upload_check.py`, with zero console errors in each.

**Hosting is local and deliberately stays local.**
Cloud hosting was scoped before being declined, and the constraint is worth recording for whoever asks again: the map alone needs about 81 MB of artifacts, but retrieval needs the 963 MB ARCHS4 memmap resident enough to be scanned per query, which puts a real deployment at roughly 1.1 GB and 2-4 GB of RAM before the upload path adds torch and a 547 MB checkpoint.
`flyctl` is installed and authenticated and `gh` is authenticated, but there is no Docker daemon on this machine and `hf` is not logged in, so Fly with a remote builder was the only option that needed no new account.
The decision was to run locally instead, so none of that was built.
The app serves at `http://127.0.0.1:8050`, which is the argument parser's default and does not cross a network.

**Two orphaned app processes were found still running.**
One had held port 8050 for eight and a half hours, from the previous afternoon, which meant it was serving pre-merge code while looking exactly like a healthy server.
It was stopped so the canonical port could serve the merged tree; a second orphan on port 8061 was left alone.
This is worth watching for: `app.py` started in the background survives the session that started it, and a stale instance answers 200 on both routes.

**The hosted process was verified directly rather than by proxy.**
Each e2e suite boots its own server, so passing suites say the code works, not that the running instance does.
One real query driven through the browser against the live process returned 5 hits in 0.9 seconds, which matches the documented cached-path timing, with the banner correctly naming the precomputed path, and `/map` drew all 942,563 glyphs in 1.8 seconds.

**`MEETING_QA.md` was committed, but five of its answers had to be rewritten first.**
It was written against the codebase as it stood at the meeting, and file ingestion and cohort pooling have both shipped since, so answers stating that neither existed were not stale but false.
Committing it as found would have put "no upload feature exists yet" into a repository where that feature has a design doc, an e2e suite, and a verified cosine 1.0 round trip.
The rewritten answers are marked as changed rather than silently corrected, so the document still reads as a record of what was asked.

**One correction caught before it shipped, which is the transferable part.**
The rewritten upload-security answer initially claimed the app does not bound upload size.
It does: `MAX_UPLOAD_BYTES` is 200 MB, enforced both as Flask's `MAX_CONTENT_LENGTH` (`app.py:262`) and again after the base64 decode (`bridge_rna/callbacks.py:1004`).
The claim was written from the shape of the code rather than from the code, which is exactly the failure this repository's documents are otherwise good at avoiding.

**Two suspected interface defects were investigated and both were deliberate.**
The projection readout's trailing separator on a wrapped line is a documented choice: `map.css:97-104` explains that binding the separator to the following chip instead would strand a `·` at the start of every wrapped line.
The inspector appearing to say "Run a search" after a search had run was an artifact of screenshotting before the callback settled; it resolves to the query's own details within 1.5 seconds.
Neither was changed, which is the right outcome for a check that finds nothing.

## 2026-08-06 (the map keys every mark it draws; both pooled queries get described)

A copy pass over both views, plus one design change and two defects the audit behind it turned up.
Full design document: [`docs/design-notes.md`](docs/design-notes.md#map-key).

**Seven sentences deleted from the interface.**
"Not a difference vector." / "Nothing is dropped for you." / the three-line metadata-enrichment cost note / "Colours all 942,563 points." / the Tissue color-by's anatomical-vocabulary paragraph / "One glyph per sample; zoom re-samples the visible window." / "Each glyph is a pooled member; the query itself is a mean of them and has no position here."
Each was either a fact the control already carried, a reassurance against a fear the interface never raised, or a definition-by-negation aimed at a suspicion nobody had.
The long map caveat about cosine rank went too; its last sentence was kept and rewritten to stand alone: "Hover a hit for its rank in the search and its rank on the map. The two disagree: this is a projection of 512 dimensions into two."
`test_the_removed_copy_stays_removed` pins all of them, because prose regresses silently and nothing else in the suite would notice a paragraph coming back.

**The map view spells `color`.** Strings, comments and identifiers, including `_colour_plan` -> `_color_plan`. This was drift rather than a choice: the package is `colorby.py`, the control is `#color-by`, the functions were already `color_for_index` and `covers_corpus`. `test_the_map_view_spells_color_the_american_way` keeps it.

**The floating legend became the map's key.**
With a comparison drawn the map carries four encodings at once - corpus glyph hue, member fill hue, hit ring shape, corpus glyph shape - and it explained one.
Ring shape had no key anywhere, which is the worst of the four: in a comparison the hits outnumber the members and are the thing the feature exists to show.
Neither did the diamond that has meant "one of the 2,108 spaceflight samples" since the map was built.
The panel now runs retrieval key / color list / corpus shape footer, ordered by how transient each is, and only the color list scrolls.

**A comparison's key is grouped by role, not by cohort.** The two member rows sit adjacent and differ only in hue; the two hit rows sit adjacent and differ only in shape. The reader sees each channel vary with the other held fixed, so the layout is the explanation and the sentence that used to assert it could be deleted rather than reworded. Grouping by cohort was built first and buries exactly that.
Shapes are CSS, **hues come from `theme` inline** - which removes the last place a cohort hue was written twice, since the rail's swatches had mirrored both hexes into `map.css` by hand.
The key follows the plot into 3-D, where a member is a diamond because `Scatter3d` rejects `star`.
The rail keeps one line of tick feedback; the swatch key and its paragraph are gone.

**Both pooled queries are now described.** Arming a comparison ran a second independent pooled query whose size and stability were stated nowhere, while the network and the map both gave it a color. `STABILITY_BY_K` is a function of size, so an overlap of 0.25 between a cohort of 12 at 0.81 and one of 2 at 0.34 is not the same finding as 0.25 between two cohorts of 12 - and the number that decides which it is was off screen. Each query now carries a card under its own picker, with a role line and the contrast facet, only when there are two.

**Two defects, neither in scope, both found by auditing marks against explanations.**
*3-D silently discarded the OSDR overlay's diamond and its white ring* - `_scatter`'s `Scatter3d` branch passed no `symbol` and hard-coded `line=dict(width=0)`, so 2,108 spaceflight samples arrived as plain circles in the same palette hue as the 940,455 beneath them, contradicting `render.py`'s own docstring. `test_osdr_markers_are_visually_distinct_from_the_cloud` missed it because it only ever ran `("pca", "2d")`. This was a prerequisite for the corpus key, not a bonus: a key asserting a diamond 3-D does not draw is worse than the silence it replaced.
*A hit retrieved by both cohorts named one arm on hover.* Two traces at one coordinate, one tooltip per position - so for exactly the points a comparison exists to show, one arm's rank and cosine were unreachable, while `render.py` justified dropping the rank numerals on the grounds that the hover said more. A pre-pass now indexes each drawn point by the cohorts that retrieved it. The **marks** stay emergent; only the hover reads across the arms.

**Two bugs of my own that only a screenshot caught.** The divider under the retrieval key was `.bm-key:not(:last-child)`, which can never fire - each key is the only child of its own slot. Rewritten as a modifier class, it then landed on one of the two return statements, because the comparison branch returns from a different indent. Both key tests now assert it. Neither failure was visible to any assertion.

Tests: 307 unit (was 290), 242 browser checks (was 205) - 50 map, 68 upload, 124 cohort. All passing.

**Open, not addressed:** the header subtitle reads "NASA spaceflight transcriptomes, against all of Earth's" and ends without an object. It has been that way since the merge commit and is not a regression, but it reads as a truncation. Left alone because it is the product's tagline and rewriting it is an editorial call, not a bug fix.

## 2026-08-05, later (cohort UX narrowed, and the comparison reaches the map)

Four changes, two of them removals, plus two bugs that the work uncovered rather than caused.

**The facet registry is down to three: study, tissue, spaceflight arm.**
Sex, strain, genotype, habitat, mission duration and diet are deleted.
They were offered because `cache/osdr_metadata.parquet` already carried them, which is not a reason.
Every one of them could only ever *split* a cohort, and `STABILITY_BY_K` is a function of size (0.51 at k=3 against 0.81 at k=10), so the six controls did nothing but trade away the quantity pooling exists to buy - in exchange for a contrast the two-arm comparison answers attributably.
Nine chips of which six were off also read as a definition you are expected to tune rather than as the curated ISA-Tab grouping OSDR publishes.
Re-adding one is a single line in `FACETS`; nothing else hard-codes a facet, which the deletion confirmed by touching no other source file.

**`R̄` is gone from the cohort card and the inspector.**
Across all 212 real cohorts its median is 0.9991 and it is no lower at k=2 than at k=30, so it never separated a group worth trusting from one that was not, while a number pinned within a thousandth of its maximum sitting beside one that genuinely varies is read as a grade.
`resultant_length` is deleted rather than left unused; the measurement stays in [`docs/design-notes.md`](docs/design-notes.md#cohort-pooling).
The **per-member** leave-one-out cosine and the outlier flag stay: that statistic varies within a cohort, names an individual animal, and is what the exclude checkbox acts on.

**A comparison now draws both cohorts on the map.**
It drew cohort A alone and said nothing about the other arm, which was an omission rather than a limitation - B's hits already carried `archs4_index`, and only its member list was missing from the payload.
Three independent design passes (scientific honesty, visual legibility, the researcher's actual task) reached the same answer, and the same encoding.
**Hue for members, ring shape for hits, rings always white.**
Lifting the network's blue/warm/teal onto the map is dead on arrival: against the worst categorical tissue hue on `PLOT_BG` they measure 1.03, 1.00 and 1.07 to 1, which is the finding `theme.py` already records as the reason the ring is white.
Gold `#ffc233` against teal `#0bab9f` is dE2000 43.4 normal and 31.7 at worst under simulated CVD, against the palette's 8.4 bar, and hue is safe on a member because a member is a filled mark whose white outline carries its contrast.
Both hit symbols are in `Scatter3d`'s vocabulary, so 2-D and 3-D encode a hit identically.
**A shared hit is emergent, never computed**: it is in both hit lists, so it gets both traces and draws as a ring inside a square, and the map's shared count therefore cannot drift from the banner's.
The "Show it on the map" tick became one tick per cohort with a colour key under it, and framing follows the ticks.
Rejected with reasons in [`docs/design-notes.md`](docs/design-notes.md#cohort-retrieval) section 9: a convex-hull footprint (claims territory the cohort does not occupy, and invites area comparison across projections that preserve neither), connecting polylines (already rejected for the single-cohort overlay, and the reason survives doubling), a dedicated shared hue.

**Three pre-existing defects fixed on the way.**
The halo scaled with membership - every member carried a 46 px ring at 0.50 alpha, so a 38-animal cohort composited into a teal disc; alpha is now `0.50/sqrt(k)` floored at 0.14.
Map rank was measured from `query_points[0]`, whichever animal came first in metadata order, and is now measured from the nearest member of the cohort that retrieved the hit.
A B-only hit and the second query star both opened "No metadata found", because the inspector looked node ids up in cohort A's hits alone; the map offer counted A's hits alone too.

**Two bugs the browser sweep found, both real and both user-facing.**

*The router repainted every view on arrival, and raced the user.* `serve_layout` paints the requested view server-side, but `dcc.Location` publishes `pathname` once it mounts and Dash reads that as a change, so `prevent_initial_call` was not enough. Rebuilding the retrieval view reads the OSDR catalog, so the response landed a few hundred milliseconds after load and overwrote whatever had happened meanwhile: clicking Cohort on arrival opened the cohort panel and then closed it again, **6 times out of 6**, while the click's own callback had run and returned the right answer. `route-store` records what was painted, `app.navigation_for` is the decision, and it is split out of the callback so it can be tested without Dash plumbing. This also removes a full view rebuild from every navigation.

*A refinement test had never tested anything.* `test_adding_a_facet_only_ever_splits` compared a partition with itself: the synthetic fixture corpus gives every study exactly one tissue and one arm, so all four facet combinations produce the same 12 cohorts on it. It ran green from the day it was written. It now runs the chain study -> +tissue -> +arm on the `two_arm_study` frame and asserts the sizes 1 -> 2 -> 6, so it cannot go quiet again.

**An adversarial review of the branch found three defects in it, and they are worth recording because two were introduced by the fix for something else.**

*The second query star crashed the inspector.* The branch added a `query2` case to `build_details_panel` precisely because clicking that star reported "No metadata found" - and the new branch called `_build_query_details(query_b)` with one argument against a signature whose `compact` has no default. TypeError, so the callback errors and the inspector silently keeps showing the previous node, which is worse than the message it replaced. The browser check counted the `query2` node without ever clicking it, so 286 green tests said nothing about it.

*An uploaded search was announced on the map as "0 pooled cohort samples".* Rewriting `_retrieval_overlay` hoisted the `query_label` assignment out of the `if query_points:` guard that used to protect it, so any retrieval whose query has no coordinate - which is every uploaded one, since `UPLOAD|...` matches no `sample_key` - fell into the pooled branch with zero members. A strict regression from `main`, which produced an empty label and let the rail say "an OSDR sample".

*The hover called a single query sample a "pooled member".* The new map-rank suffix was unconditional. It is now earned by k >= 2.

Each has a test that fails without its fix. The lesson worth keeping is the shape of the first two: both are a *new branch added to fix a reported fault*, and neither was exercised by the check that reported the fault - one counted a node without clicking it, the other never ran the upload path against the changed function.

**The map key follows the ticks, not the payload.** Unticking an arm left the key still listing it with a hit count. This map already holds that a key is read as "what am I looking at" rather than "what exists" - it is why the colour legend recounts itself per figure and drops an empty category - so the key now marks a hidden arm as not shown. It needed splitting into its own callback, because it has to read the ticks that `show_retrieval_group` writes.

**The browser suites now count their own checks.** The documented totals were hand-written and had drifted - CLAUDE.md said 173 where REFERENCE.md said 202, and the cohort file's documented 60 was never an actual count of anything. Each `Checks` instance now reports what it ran.

## 2026-08-05 (cohort retrieval built, validated on the real corpus, and shipped)

[`docs/design-notes.md`](docs/design-notes.md#cohort-pooling) had specified and measured this feature on 2026-07-30 and left it unbuilt.
It is built now: a fifth query-vector source that pools an experimental group into one query, a Sample / Cohort / Upload switch on the retrieval rail, an optional two-arm comparison, and `precompute/validate_cohorts.py` as the honesty gate.
Design and every measurement: [`docs/design-notes.md`](docs/design-notes.md#cohort-retrieval).

**A cohort is study x tissue x spaceflight arm by default, and the user can retune it.**
That is the ISA-Tab factor grouping OSDR already curates: 212 cohorts with two or more members across 70 studies, median 10, max 38, grouping 2,105 of the 2,108 embedded samples.
Three facets are offered as chips: study, tissue and spaceflight arm. (Six more were offered at first - sex, strain, genotype, habitat, duration, diet - and were removed on 2026-08-05; see that entry.)
**Study is pinned and cannot be unticked**, because random samples from one study already reach 0.9805 mean pairwise cosine against 0.9933 for a real cohort, so pooling across studies would average across the corpus's strongest batch boundary.

**The case for the feature is stability, not outlier protection, and it is now measured over all 212 cohorts rather than a sample.**
Pooled leave-one-out top-5 agreement is **0.738** against **0.161** for a single sample, a **4.6x** gain.
Against a structure-free null (k random OSDR samples) at 0.331, the cohort definition is worth **+0.407**.
Against a within-study null at 0.683, tissue and arm are worth **+0.055** on top of the study, which is the uncomfortable number and is stated in the docs rather than buried: a pooled query is a cleaner measurement of "this study's samples" than of "this biology".

**Three findings from building it that were corrections rather than choices.**

*The identity check failed, and the reason was better than the check.* Pooling one sample normalizes it twice, so its query vector differs from the plain cached one by 7.45e-9 - a single float32 ulp, cosine 1.0 - and scores differ by 1.19e-7. That is enough to reorder: the first differing rank is 23, where the score gap to rank 24 is **exactly 0.0**. The two runs permute an exact tie. The gate is now float32 score agreement plus an identical top-20 in order, and the divergence depth is printed rather than hidden.

*The stability-versus-k curve was noise at first.* Two cohorts per size gave 0.38 at k=5 beside 0.90 at k=6. Re-run over every cohort and bucketed, it is 0.34 / 0.51 / 0.55 / 0.72 / 0.81 / 0.86 for k = 2 / 3 / 4 / 5-9 / 10-14 / 15+. Even then 5-6 and 7-9 inverted by 0.04 against a within-bucket sd of 0.18, so `validate_cohorts.py` merges adjacent buckets that invert - a bigger cohort must never be reported as less trustworthy than a smaller one. `LOW_N_THRESHOLD` is 5 because that is the first bucket to reach 0.70, and a test pins the shipped curve monotone.

*Two Dash callbacks were firing at page load.* Restyling the action slots on the initial call remounted the buttons inside them, and Dash fires a callback when an input component newly appears - so the cohort and upload searches both ran at `n_clicks: 0` and the canvas greeted every visitor with "Cohort retrieval failed". Fixed by giving the mode switch `prevent_initial_call` (the layout already renders the right initial state) plus an `n_clicks` guard in both callbacks. The browser suite now checks for it by name.

**Interface.** The rail's two stacked query sources became a three-way tablist, so it is shorter than before rather than longer. The confidence card leads with **result stability** (a property of k, and the number that says how far to trust the list) and put `R̄` second and quieter. (`R̄` was removed on 2026-08-05; see that entry.) Low N is amber, not red, and names the measured number rather than the word "low". The member list shows each sample's leave-one-out cosine and lets you exclude one; nothing is ever auto-dropped. Excluding a member restates every number on the card.

**The comparison runs two independent pooled queries, never a difference vector.** `centroid(flight) - centroid(ground)` is not a transcriptome, and the corpus-level version of it was already built and rejected (r = -0.990 with PC1). Only siblings differing in exactly one facet are offered, so the reported Jaccard overlap is attributable. Measured live: OSD-137 Liver Basal Control against Liver Ground Control share 2 of 8 retrieved samples, overlap 0.25.

**The map draws every pooled member, not one point.** A cohort's query vector is a mean and no projection was fit on it, so there is no coordinate to draw for it; inventing one would be a lie. `_retrieval_overlay` carries `member_ids` and the renderer draws all of them, slightly smaller so a 38-animal cohort reads as a constellation.

**Testing.** 258 unit tests (34 new), 202 browser checks (60 new in `tests/e2e_cohort_check.py`), and 6 corpus-scale checks in `precompute/validate_cohorts.py`, which scores 9,270 query vectors in one 73-second memmap pass. Two existing test helpers needed real fixes rather than workarounds: `tests/test_app.py` raised `TypeError` on pattern-matching dict ids and could not check them at all, and `tests/e2e_upload_check.py` had to learn to open the Upload tab.

**Open.** The within-study margin of +0.055 is small and worth revisiting if the cohort definition is ever extended. `sibling_cohorts` offers tissue contrasts as well as arm contrasts, which is correct but was not the original intent, and it is worth watching whether users read a tissue overlap the same way.

## 2026-07-30 (file ingestion verified in a browser loop; two defects fixed; cohort pooling measured)

Three things, in order.

**An example input file now ships.** `examples/osdr_upload_example.csv` is two real columns of OSD-100's counts matrix - one spaceflight eye, one ground control - with all 55,536 gene rows intact, 1.3 MB.
Both columns are cached OSDR samples, which is the point: the file is simultaneously the format documentation, the E2E fixture, and its own correctness oracle, because an upload of either column must return exactly what the sample picker returns for that sample.
`examples/README.md` states the contract, what is accepted, what is rejected and why, and the fact that **no metadata is required or accepted** - the query vector is a pure function of one counts column, so no metadata a user could supply would move a single hit.

**File ingestion was driven in a real browser, in a loop.** `tests/e2e_upload_check.py`, a sibling of `e2e_check.py` and likewise not collected by pytest: 97 checks, about eight minutes, three cycles through one long-lived page.
The loop is the design, not thoroughness theatre. A one-shot upload check passes on a page that leaks state between runs, so every fixture runs three times through the same page and every cycle must reproduce cycle 1 step for step, which it does.
Correctness is anchored to the catalog path rather than to a golden file: uploaded FLT and GC columns must return the catalog's exact hits and scores for `OSD-100|...FLT_Rep1_M23` and `...GC_Rep1_M33`. Format variations (single-column, version-suffixed IDs, TSV, gzip) must all return that same answer; human Ensembl IDs, gene symbols, and a file with no sample columns must be rejected with their reason and draw nothing; and a valid upload straight after a rejection must be correct again.

Two harness traps cost a run each and are worth recording. Dash 4 portals an open dropdown menu to a `.dash-dropdown-content` at the end of the body, so typing at the closed trigger is a **silent no-op** - the first version selected nothing and tested the same column twice while reporting success. And Playwright's `:text-is()` matches only the deepest element holding the text, so it never matches a `<label>` wrapping a `<span>`, which is exactly how Dash renders an option.

**Two real defects, found by that testing and fixed.**

*Staged uploads accumulated without bound.* Every upload wrote a `NamedTemporaryFile(delete=False)` that was never removed: one looped run left **32 files and 29 MB** in the system temp directory, and they outlived the process. Three bounds now hold it: staged files live in one process-owned directory removed at exit, a session's previous file is unlinked when its next upload arrives, and a directory abandoned by a killed process is reaped by the next run. Steady state is one file per active session; measured, ~30 uploads now leave 1 file where they left 30.
The reaping is PID-tagged rather than signal-based, and the reason is worth keeping: `atexit` does not run on SIGTERM (how a supervisor stops a server) or SIGKILL, and a signal handler is not an option either, because uploads arrive on Dash's request threads and `signal.signal` may only be called from the main one. A first attempt did install a SIGTERM handler; it silently never fired for exactly that reason, and the E2E caught it. PID reuse can only make a dead directory look alive, delaying a cleanup - it can never remove a live server's file. `os.kill(0, 0)` addresses the process *group*, so PID 0 is excluded from the liveness probe explicitly, with a test.

*The inspector claimed an OSDR study for uploaded samples.* `_build_osdr_query_metadata_block` ran unconditionally, so an uploaded sample rendered an "OSDR study" section repeating the "Uploaded file" study ID already shown under Identity, with a "Study title" that can never fill, and sent an OSDR lookup for a study that does not exist. It now returns nothing unless the study ID is a real accession.

224 tests pass (was 219), 45 browser checks pass, 97 upload browser checks pass.

**One observation, deliberately not acted on:** after a failed embed the network is replaced with "Embedding failed" while the inspector still describes the *previous* successful query, because the failure path returns `no_update` for `hits-store`. It is a mixed state. Clearing it would mean clearing `hits-store`, which lives on the shell so the map can draw a retrieval you ran before walking over to it - so this is a cross-view semantics decision, not a local fix, and it is Josh's call.

**Cohort pooling was measured and specified, not built.** Full analysis in [`docs/design-notes.md`](docs/design-notes.md#cohort-pooling); the headline is that the measurements change why the feature is worth building.
Mean pooling is exactly "average the members' cosine scores", weighted by L2 norm - so normalize each member first, because invariant 2 already establishes that norm is transcriptome concentration and not a nuisance scale. Averaging embeddings was checked against the biological alternative on five real cohorts: the pseudo-bulk embedding (counts summed, embedded live through `embed_upload.py`) sits **closer to the spherical centroid than the cohort's own members do**, in all five, so the centroid is not an off-manifold artifact.
The premise needs correcting, though. Cohorts have almost no outlier problem - mean pairwise cosine 0.9933 against 0.8826 for random same-size groups - and yet **two replicates of the same cohort share on average 0.13 of their top-5 hits**, sometimes nothing at all. The cause is a scale mismatch: the entire top-500 of the 940,455-sample index spans a cosine range comparable to the gap between two animals in the same cage. Pooling raises leave-one-out top-5 stability from 0.13 to **0.78**, and that six-fold gain, not outlier protection, is the case for the feature.
The caveat to carry: random samples from the same *study* already reach 0.9805, closing 84% of the distance to a real cohort, so most of a cohort's coherence is batch. A within-study null is the first thing to run before shipping.

## 2026-07-26 (screenshot set, and the layout bug it exposed)

Captured `screenshots/`, fourteen retina-scale PNGs (1680x1010 at 2x) of the real app driven end to end by Playwright against the real `cache/`: four of the retrieval view, ten of the map.
The driver is `tests/screenshots.py`, a sibling of `e2e_check.py` - same harness, opposite purpose, one asserts and the other composes - named so pytest does not collect it, and it takes about ten minutes.
The driver waits on facts the page reports about itself - glyph counts, banner text, a populated inspector - rather than on fixed sleeps, so a slow render produces a late screenshot instead of a blank one.
The set is deliberately a walkthrough rather than a gallery: pick a study and sample, search, open a hit, widen to top-20, then the whole corpus under all three projections, the OSDR-only coverage case, a zoom that re-samples 942,563 points down to 337,542, a hover card, 3-D, and finally the same retrieval drawn and framed on the map.
The query throughout is `OSD-137|Mmus_BAL-TAL_LVR_FLT_Rep1_F1`, a 39-day spaceflight mouse liver, whose nearest Earth analog is a GEO mouse liver at cosine 0.9996.
The folder itself is untracked - 22 MB of PNGs is a lot to put in git history when the driver is committed and regenerates them.
Re-running it from the committed copy reproduced eleven of the fourteen byte-for-byte; the three that differ are the wheel-zoom detail view, the hover inside it, and the 3-D camera drag, which are the only shots whose framing comes from mouse gestures.

**Reviewing the shots found a real layout bug, now fixed.**
`.app-shell` declared `min-height: 100%` where it needed `height: 100%`.
A floor is not a ceiling, so the shell grew to fit its tallest child: opening a hit whose GEO record ran long took the page from 1010 px to **1420 px**, pushing 410 px below the fold.
The "Generate AI summary" button went off screen, and the network canvas - `height: 100%` of a column that had just got taller - was cut off at the bottom of the window, which is what made the top-20 network look clipped.
Every `overflow: hidden` and `min-height: 0` in `retrieve.css` already assumed a fixed-height shell; only the shell itself did not.
`.app-grid` also needed an explicit `grid-template-rows: minmax(0, 1fr)`, because an implicit `auto` row is sized by its tallest item's content and would have re-created the same growth one level down.
With both, the page stays at exactly the viewport height and `.details-panel` scrolls its own overflow, which is what its `overflow-y: auto` was there for all along.
Verified at 1010 px and 800 px viewport heights; the map view is unaffected at both.

Five new checks in `tests/e2e_check.py` section 7 pin it, because no Python test can see a CSS layout: the page must not grow when the inspector opens, the inspector must scroll instead, and the AI panel must stay on screen.
211 tests pass, 45 browser checks pass (was 40).

**One thing observed and deliberately not changed.** The map's hover card takes Plotly's default background, which is the trace's own colour, so hovering a Liver point gives an orange card and an "Other" point a grey one.
The retrieval half fixed exactly this in `figures.py` by pinning `hoverlabel` to a white card with an explicit font colour.
Doing the same on the dark plot canvas is a defensible change but a design one, and the palette there was validated as a set, so it is left for Josh to call rather than made unilaterally.

## 2026-07-26 (slide deck source doc)

Added `docs/slide-deck-source.md`, a talk-ready source document: motivation (2,108 spaceflight samples against 940,455 Earth samples, 446 to 1), the end-to-end method, the evidence, the honesty section (the three rejected candidates and the arbitrary-projection null), the model, the visualization, the generalization argument beyond space biology, a 21-slide proposed order with speaker notes, and a number sheet for the appendix.

Every figure in it was pulled from `REFERENCE.md`, `README.md`, or read directly off the artifacts.
Two facts were read off the checkpoint for this doc and were not previously recorded anywhere: `ckpt['config']` carries **`mask_ratio` 0.15**, lr 1e-4, 20 epochs with early stopping (patience 5), balanced shard sampling; `ckpt['run_metadata']['dataset']` carries **640,000 train / 160,000 validation samples**; and the checkpoint's top level carries `epoch` 20, `train_loss` 0.1481, `val_loss` 0.1499, `total_params` 45,593,601.
Worth folding into `REFERENCE.md` section 1, which currently records the architecture half of `ckpt['config']` but not the training half.

One naming point the doc settles, since Josh's framing was "BERT": the model is a **BERT-style masked-value transformer encoder**, and that is the phrase to use.
It masks 15% of genes exactly as BERT masks 15% of tokens, but the head is `nn.Linear(hidden, 1)`, so the objective is regression of a masked expression value rather than classification over a vocabulary, and the shipped checkpoint's `feature_type: flash` means it runs exact scaled-dot-product attention, not the FAVOR+ linear attention the "Performer" in `ExpressionPerformer` refers to.
## 2026-07-23 (file ingestion: embed an uploaded OSDR sample live)

The Retrieve view can now take an OSDR sample the corpus has never seen: upload its counts, embed it live, and get the identical output (network graph + inspector + optional LLM summary) the picker produces, scored against the same 940,455-sample ARCHS4 index.

**It is a fourth query-vector source, not a new pipeline.** `bridge_rna/retrieval.py` was already built around one fact - the cosine scan (`_topk_cosine_from_memmap`) is shared, and the cached/precomputed/demo paths differ only in where the 512-d query vector comes from. Uploading is that fourth source. Everything downstream - the scan, the offline annotation (`_annotate_from_cache`), the `archs4_index` map join - is reused unchanged, so an uploaded sample's hits carry the same schema (gse / title / tissue / species + a map position) as a cached OSDR sample's. `run_uploaded_retrieval` returns mode `"uploaded"`, and the status banner names it via the shared `_retrieval_phrase`.

**The embedding is a subprocess, by the same rule the demo path follows.** The serving app never imports torch (pinned by a test), so `precompute/embed_upload.py` loads the checkpoint, embeds one counts file, writes a 512-d npy, and exits; `bridge_rna.retrieval.embed_uploaded_counts` shells out to it. The preprocessing is not re-implemented - it reuses the exact symbols funnelled through `manifold/bridge_rna.py`, so an uploaded sample is embedded in the same gene order, ortholog mapping, TPM/log1p pipeline, and encode call as the corpus. **Invariant 1 (the gene-digest gate) is enforced before any vector is produced.**

**Validated end to end on the real model and corpus.** Embedding OSD-100's own counts file through the upload path reproduces its precomputed cached vector at **cosine 1.00000000, max abs diff 0.0** - the definitive check that scores are comparable. A full uploaded search of the eye sample `Mmus_C57-6J_EYE_FLT_Rep1_M23` against all 940,455 ARCHS4 samples returns eye-tissue analogs (GSM6204794, GSM4256053) in its top 5, annotated and locatable on the map. Input contract: mouse Ensembl-indexed counts CSV/TSV (OSDR is Mus musculus); a file that maps zero orthologs, or a digest mismatch, is refused with a clean one-line reason, never embedded into a meaningless vector.

UI: a `dcc.Upload` dropzone and a sample-column picker in the Retrieve rail, a separate Embed-&-search callback writing the shared outputs with `allow_duplicate=True`. Downstream callbacks (details, AI summary, See-on-map) resolve the query row from a `query` dict now carried in the hits-store payload, so they work for a sample that is not in `samples_df`. Flask `MAX_CONTENT_LENGTH` capped at 200 MB. Tests 219 (8 new in `test_upload_ingestion.py`, including the live-vs-cached parity gate and the gene-digest abort). Design doc: [`docs/design-notes.md`](docs/design-notes.md#file-ingestion).

## 2026-07-23 (spectral init restores the species separation)

Josh reported that even at `n_neighbors=30` the map looked less segmented than the version he remembered, specifically the human/mouse split. He was right, and it was not `n_neighbors`.

**The cause was the initialization, and it had been hiding in a commit from 2026-07-22.** The original build and the 07-21 retune both used UMAP's default `init="spectral"`. The full-corpus rewrite (43f3af1) switched to a PCA init in the same commit that removed the landmark transform, because spectral through UMAP's own path wants a 942,563 x 970 float64 Lanczos basis (7.31 GB) and drove the machine into swap. That switch was never separately measured against the thing it cost.

Measured now, on a 120,000-point sample with everything else held fixed:

| init | 25-NN species purity | species silhouette |
| --- | --- | --- |
| PCA (was shipped) | ~0.999 | 0.026-0.052 |
| spectral (now) | ~0.999 | 0.356-0.461 |

Species is ~100% pure locally under either - it was never *mixed* - but the global arrangement is completely different: PCA init scatters the two species as many small interleaved islands, spectral consolidates them into two territories. Local metrics cannot see that, which is why `--quality` scored the PCA build as fine and why the regression shipped. On the real full corpus the shipped 2-D map went from species silhouette 0.027 to **0.356, 13x**.

**The 7.31 GB was an artifact of one default, not of the mathematics.** `_spectral_layout` sizes its Lanczos basis as `max(2k+1, sqrt(n))`, and the `sqrt(n)` term is 970 at this corpus size when only 3-4 eigenvectors are wanted. Computing the eigenvectors directly with a small basis (`ncv=32`) and a shifted operator (largest eigenvalues of `2I - L` are the smallest of `L`, and Lanczos converges on largest far faster) costs **20-22 s and 241 MB** at full scale. `umap_init_from_spectral` in `build_projections.py`; `--umap-init pca` reproduces the old build.

The rail's init chip is now derived from the record (`spectral init` / `PCA init`) rather than hardcoded, so it cannot say PCA after a spectral build. OSDR spread ratio dropped 0.921 to 0.759, which is expected and not a regression: the all-mouse OSDR corpus now sits in the mouse territory rather than being spread across a map where the species were interleaved.

Tests 210, plus two in `test_projections.py` pinning that the spectral init is cheap/deterministic/scaled and that it separates a graph-community the PCA init interleaves. 40 browser checks pass. UMAP rebuilt in ~14 min; t-SNE preserved via the stats merge, not re-run.

## 2026-07-23 (t-SNE as a third projection, UMAP back to n_neighbors=30, parameter readout on the rail)

Three changes, opened by an observation: on the real map the species split looked visibly less separated than it had before, and the question was why.
The answer turned out to be a tuning decision that had never been scored on the real corpus.

**1. UMAP's `n_neighbors` went back to 30, reversing the 15 shipped on 2026-07-21.**
Prompted by a visual observation - the species split looked less separated than it used to - but settled by measurement, and the measurement said something better than the observation did.
Scored on the real corpus with `validate_artifacts.py --quality --compare`, **30 beats 15 on both metrics in both dimensionalities**: umap2 recall 0.3955 to 0.4140 (+4.7%) and purity 0.5838 to 0.6014 (+3.0%), umap3 recall 0.4596 to 0.4746 and purity 0.6169 to 0.6212. The OSDR spread ratio went 0.850 to 0.921.
So there is no local-for-global trade to weigh. 15 was simply worse on the full corpus, including on the two local metrics that were used to pick it.

**The flaw was the subsample, not the metrics.** The 2026-07-21 experiment fitted every candidate on 60,000 points. `n_neighbors` is a density parameter: fifteen neighbours out of 60,000 is roughly sixteen times as large a share of the manifold as fifteen out of 942,563, so the same integer cannot mean the same thing in both corpora.
The transferable lesson is that **a hyperparameter scaling with corpus density cannot be tuned on a subsample of that corpus**, whatever it is scored on.
A first draft of this entry blamed the metrics for being too local; the `--compare` run disproved that and the entry was corrected rather than left standing.
The metric half of the 2026-07-21 decision - cosine on raw 512-d instead of euclidean on PCA-50 - is untouched and permanent.
Full write-up in `REFERENCE.md`, "n_neighbors back to 30: the subsample tuning did not transfer".

**2. t-SNE joined PCA and UMAP as a third projection.**
Not a new idea: the 2026-07-21 evaluation of ten candidate methods concluded that if a third were ever added it should be openTSNE at perplexity 30 with PCA initialization, and that is what shipped, fit directly on all 942,563 points rather than through the landmark transform that entry anticipated.

- `openTSNE`, not `sklearn.manifold.TSNE`. sklearn has no interpolation accelerator, so a corpus this size is impractical rather than merely slow, and it cannot take a precomputed neighbour graph.
- t-SNE builds its **own** k=90 graph (3 x perplexity) through the same `build_knn` call UMAP uses, rather than sharing a padded one. A k=90 NN-descent graph sliced to k=30 is not the graph NN-descent would have built at k=30.
- The self-column slice is load-bearing: pynndescent returns self in column 0 and openTSNE's own index strips it, so the graph is built at 91 and sliced `[:, 1:]`. Leaving it in would give every point a zero-distance neighbour.
- The 2-D and 3-D fits share one affinity matrix (~2 GB, the build's largest allocation). Safe because exaggeration is applied as `P *= e` and restored with `P /= e` in a finally block; measured round-trip error 1.2e-16, float64 epsilon.
- **2-D and 3-D are different algorithms.** openTSNE's FIt-SNE interpolation refuses more than two output dimensions ("currently unsupported (and generally a bad idea)"), so 3-D is Barnes-Hut, which is `n log n` with a much larger constant and dominates the build's wall clock.

**3. The control rail now states how the active projection was fit.**
`n_neighbors=30 · min_dist=0.1 · cosine · PCA init · fit on all 942,563 points`, sitting directly under the Projection pills the way the coverage readout sits under the color-by dropdown.
It reads `projection_stats.json` through a new `data.projection_stats()` loader and never constants in the serving code, so it cannot stay confident while the cache goes stale.
It takes the dimensionality as a real input because t-SNE's gradient method genuinely differs: 2-D says FIt-SNE, 3-D says Barnes-Hut.
A key the record does not carry drops its chip rather than rendering blank, so an older cache shows fewer parameters instead of empty slots.

Supporting changes:
- `projection_stats.json` is now **merged** rather than rewritten, so rebuilding one method does not erase what the others recorded. The merge is abandoned if the corpus row counts changed.
- `layout.METHOD_LABELS` drives the pills, their disabled state, and the default, so a fourth projection is one line rather than four edits that can disagree. An unbuilt method is disabled and visible, not hidden.
- `validate_artifacts.py` walks one `_COORD_PATHS` list (six entries now) instead of two that could drift, gates t-SNE on quality the way it gates UMAP, and prints `SKIP` rather than failing for a stage the build record shows was never run.
- `.bm-hint` moved from `--text-muted` to `--text-secondary`: `#8a99ac` at 11.5px measures 2.90:1 on the white panel and fails WCAG AA. Unrelated to this work, found while adding the adjacent rule, fixed anyway.

Measured on the real corpus after the build (`--quality`, 60,000-point sample, null purity 0.0710, 512-d ceiling 0.6267):

| coords | kNN recall @15 | 25-NN tissue purity | share of recoverable |
| --- | --- | --- | --- |
| pca2 / pca3 | 0.0374 / 0.1199 | 0.1654 / 0.2758 | 17.0% / 36.8% |
| umap2 / umap3 | 0.4140 / 0.4746 | 0.6014 / 0.6212 | 95.4% / 99.0% |
| tsne2 / tsne3 | **0.5124 / 0.5179** | 0.6182 / **0.6364** | 98.5% / **101.7%** |

t-SNE beats UMAP on both metrics in both dimensionalities, which is what the subsample evaluation predicted and is the one prediction from it that did transfer.
`tsne3` scoring above the 512-d ceiling is real rather than an error: collapsing 512 dimensions onto 3 averages away variation that is not tissue-related, so neighbourhoods get purer than they were in the original space. Read the share column as "how much survived", not as a score out of 100.

Build cost, one uninterrupted run: PCA 4.8 s, k=30 graph 130 s, UMAP 326 s + 347 s, k=91 graph 636 s, affinities 18 s, t-SNE-2d 407 s, **t-SNE-3d 8,128 s**. Total ~2.8 hours, of which the 3-D t-SNE is 81%.
That one stage is expensive for a library reason, not a tuning one, and it was measured rather than assumed: openTSNE parallelizes through OpenMP and the PyPI macOS wheels are built without it (`nm` finds zero `omp` symbols, `otool -L` no `libomp` in `_tsne`, `kl_divergence`, `quad_tree`), so `--tsne-jobs` is a no-op and both fits ran on one core. Its help text now says so. Building from source against `libomp` would recover roughly the core count and is deliberately not done, because threaded float summation makes the gradient order-dependent and this is the artifact every coordinate derives from.

Five defects were found by an adversarial review of the diff, each reproduced before being fixed, and all fixed. `--umap-neighbors` still defaulted to 15, so the documented rebuild command would have silently undone the change while every doc claimed 30; and `run_tsne` logged the module perplexity constant rather than the value in force, so an hours-long stage could misreport its own parameter in the log it is read back from.

Three more came from a second pass, and two of them share a root cause worth stating: **the build record is written before the fit it describes finishes.** Every stage saves its stats and its parquet before the next one starts, and the 3-D t-SNE fit is 81% of the wall clock, so a run interrupted there leaves a *complete* `tsne_*` record next to a missing `coords_tsne3.parquet`. The rail then asserted "Barnes-Hut, fit on all 942,563 points" beside a plot reading "coordinates not built yet" - precisely the failure `projection_params` was written to prevent, arriving by a route reading the record instead of constants does not close. `data.coords_available(method, dims)` now gates the readout, while `method_available` stays 2-D-only so a genuinely-built 2-D map is still offered. The third: `validate_artifacts.py` section 4 read `coords_umap2.parquet` unconditionally, so a `--skip-umap` build crashed with `FileNotFoundError` one section after section 2 had declared that same build a legitimate SKIP, killing the run before the pass/fail summary. Both are pinned by tests.

Tests: 198 to 208. The method loops in `test_data.py` and `test_render.py` now iterate `data.METHODS` rather than a literal pair, so a projection cannot ship without having been drawn. The fixture writes t-SNE coordinates and realistic `umap_*`/`tsne_*` stats, without which the parameter formatter's real path was never exercised. Browser checks 29 to 40.

## 2026-07-23 (doc consolidation into the README)

Folded the standalone explainer docs into `README.md` and removed them, so a new reader meets fewer scattered files.

What changed:
- Added a "How it works" section to the README covering the model and the shared space, retrieval, the map build, the shared tissue vocabulary, hover and inspect, the AI reading, and a "what the results mean" note on interpretation. It is condensed to what a new reader needs, not the exhaustive version.
- Deleted `docs/how-it-works.md` (a longer FAQ built earlier this session) and `docs/manifold.md`. Their necessary content is now in the README; the map-specific build notes and the synthetic dev-corpus command moved into the README's build and tests sections.
- Kept `IMPLEMENTATION.md`, `REFERENCE.md`, `CLAUDE.md`, and `progress.md`. The README still points to `IMPLEMENTATION.md` and `REFERENCE.md` for the design and the verified facts.
- The two screenshots (`docs/bridge-rna-interface.png`, `docs/bridge-rna-map.png`) stay in `docs/`.

Note on the entry below: it references `docs/manifold.md` as a live pointer, which no longer holds. That file's content is in the README as of this entry; the deeper facts it summarized were already duplicated in `IMPLEMENTATION.md` and `REFERENCE.md`.

## 2026-07-22 (README rewrite for new users)

Rewrote `README.md` to be readable for a first-time user: 400 lines down to 197.
The old README carried the full body of caveats, exact measurements, and honesty disclaimers inline, which buried the "what is this / how do I run it" a newcomer actually needs.

What changed:
- Kept: the one-line pitch, the two-view explanation with both screenshots, the quickstart (clone / install / run), optional AI setup, optional map build, tests, a trimmed project-layout table, and licensing/citing.
- Cut from the body and replaced with a short "Learn more" section pointing at `docs/manifold.md`, `IMPLEMENTATION.md`, and `REFERENCE.md`: the deep canonical-gene-list section, the "Implementation notes" (species mapping, normalization, index facts), the full "Reading the map honestly" section, the detailed "Known limitations" list, and the `demo_osdr_top5.py` CLI usage.
- The three map-reading caveats (non-quantitative distance, cross-corpus batch effect, coverage-aware colouring) are now three compressed clauses in "Learn more" rather than three full subsections; the full versions still live in the docs and the interface still discloses them.
- Simplified vocabulary throughout ("Earth studies" / "Earth corpus" instead of "ARCHS4/GEO", fewer precise counts inline).

No prose facts were lost from the repo; everything cut is still in `IMPLEMENTATION.md` / `REFERENCE.md` / `docs/manifold.md`.

## Current status: 2026-07-22 (map UI refinements)

Five changes to the map view, driven by user feedback that the interface over-explained and that some readouts were misleading below full budget.

**1. The point budget now depends on the dimensionality.**
3-D caps the ARCHS4 cloud at 40,000 for smooth rotation, but the control still offered 100k / 250k / 500k / All and silently redrew any of them as 40,000 - a control that lied about what it did.
In 3-D the tiers are now 10k / 20k / 30k / 40k with no "All"; `layout.budget_options(dims)` builds them and `callbacks.sync_budget_to_dims` swaps them (and clamps the value) when the dimensionality changes.
Switching back to 2-D restores the 100k / 250k / 500k / All tiers.

**2. Legend counts now report what is actually plotted, not the whole corpus.**
The old legend showed whole-corpus counts, which are meaningless below a full budget (a "40k" 3-D view was labelling categories in the hundreds of thousands).
`render._legend_with_drawn_counts` now recomputes each row's count per figure from the drawn ARCHS4 sample plus the OSDR overlay, so the numbers track the budget and the zoom, and a category with nothing on screen drops out of the key.
Colour and legend order are still fixed by the whole-corpus ranking, so a category keeps its colour whether or not it is currently drawn.

**3. Removed UI microcopy that read as AI-generated over-explaining.**
Gone: the projection hint ("UMAP preserves local neighborhoods…") under the UMAP/PCA toggle, and the standing "Reading across corpora" caution at the bottom of the rail.
The budget hint was trimmed to one line.
Both facts are preserved in the docs (README, `IMPLEMENTATION.md`, `REFERENCE.md`); the `.bm-caution` CSS was removed too.

**4. The README map screenshot is now the 3-D UMAP.**
`docs/bridge-rna-map.png` was a 2-D map framed on a retrieval; it is now the 3-D UMAP of the joint corpus coloured by tissue (3200x1960, captured with `scratchpad/shoot_3d_umap.py`).
The surrounding README prose was rewritten to match.

**5. Tests and the browser check were updated, not just left green.**
198 pytest tests pass (was 194): the two tests that pinned whole-corpus legend counts were flipped to the drawn-count contract, four new tests cover the dims-dependent budget tiers, the drawn-count legend, zero-count drop-out, and the 3-D cap, and the test asserting the batch-effect caution lived on the rail was replaced with one pinning its removal.
`tests/e2e_check.py` gained assertions that 3-D drops the "All" tier and caps near 40k and that 2-D restores it; all live browser checks pass.

## Current status: 2026-07-22 (later) - one app, and a retrieval 44x faster

Bridge Manifold and Bridge RNA are one repository and one application.
The merge kept all 19 of the manifold's commits rather than squashing them.

**The map made the retrieval fast.**
This was not the goal of the merge and is the most valuable thing to come out of it.
The manifold precompute had already embedded all 2,108 eligible OSDR samples with a preprocessing path checked bit-for-bit against the retrieval's own, and had already joined GEO metadata for all 940,455 ARCHS4 samples.
So the query vector never needed recomputing by a subprocess, and the hits never needed annotating over the network.

Measured on OSD-100 `Mmus_C57-6J_EYE_FLT_Rep1_M23`, top-5:

| path | wall clock | gse / title / tissue |
| --- | --- | --- |
| subprocess (`demo_osdr_top5.py`) | 22.1 s | all empty |
| cached (manifold artifacts) | ~0.5 s (warm) | populated, offline |

Identical accessions and identical scores to six decimal places.
The cached figure is the warm end-to-end `search_hits` time, measured at 0.44-0.57 s across runs; the first call after startup is nearer 0.8 s while the memmap pages in. 22.1 / 0.5 is the 44x in the heading.
`search_hits` returns which path ran so the interface can say so.

**Correction, made the same day.** This entry first said "the subprocess path stays for the 788 samples the manifold never embedded", and that is wrong for 71 of them.
Checked against each study's own counts matrix, the picker's 2,896 samples fall into three tiers, not two:

| tier | count | behaviour |
| --- | --- | --- |
| cached | **2,108** | precomputed vector, ~0.5 s, and on the map |
| subprocess | **0** | nothing reaches it while the cache exists |
| **unavailable** | **788** | no path can serve it |

**Corrected twice.** The first attempt said 788 fall back to the subprocess. The second said 717 do, having checked only whether a sample's name is a column in its counts matrix. Both were wrong, and an adversarial review caught the second.

`demo_osdr_top5.py` filters its metadata to rows *with a recorded spaceflight value* before it looks the requested name up, so 733 of the 788 raise "not found after filtering" - a different error from the counts-column one, which is why checking only for the column looked convincing. The other 55 pass the filter and match no column.

Both reproduced end to end: `OSD-141|Mmus_C57-6J_SPL_cells_Rep1_SP1` in 4 s, `OSD-462|RR10_KDN_WT_BSL_B11` in 2.3 s.

The lesson is the one this file keeps relearning: a plausible mechanism that explains the failures you looked at is not the mechanism. The second version was checked against one failing sample and it happened to be one of the 55.

- `app.py` is the single entry point: `/` retrieves, `/map` draws the manifold, one header and one port.
- `app_osdr_dash.py` (2,470 lines) is now the `bridge_rna/` package; 49 definitions were moved by exact line range and a checker asserts each appears once with a byte-identical body.
- Stylesheets are layered by load order: `00-tokens.css`, `01-shell.css`, `retrieve.css`, `map.css`.
- **194 tests pass**, up from 160, the 29 browser checks pass against the merged app, and `validate_artifacts.py` is clean.

### The two views are linked in both directions

**Retrieval → map.** A search offers "See N hits on the map", and the map draws the query as its teal star and each hit as a numbered white ring with the corpus receded to 0.35. "Frame the retrieval" zooms to a window containing all of them, which is necessary because at full-corpus scale the hits are a few pixels apart.

The translation is three lines, because there is nothing to translate: a hit's `archs4_index` is its row in the memmap, ARCHS4 occupies rows 0..940,454 of the map's point order, so the row *is* the point.

Three decisions there are about honesty rather than looks, and should survive future edits:

- **No line is ever drawn between the query and a hit.** It is the obvious and most striking choice and it would assert something false: the ranking is cosine distance in 512 dimensions and the map is a 2-D projection that does not preserve it. The hover states both orderings instead. For the OSD-100 eye query, 512-d rank 1 is only map rank 33, while 512-d rank 2 is map rank 2.
- **Every hit ring is identical** - no size, opacity or colour ramp across rank. The top five span 0.0016 cosine (the top twenty span 0.0041); any ramp would assert a difference the index does not contain.
- **Hits are white open rings, not the network graph's blue.** Measured: `#2b7fff` is 1.03:1 against `CATEGORICAL[0]`, which is Blood / immune, the largest bucket at 155,761 points, so a hit landing in 16.6% of the corpus would have been invisible. White is 3.64:1 there. Open, so the point underneath keeps its tissue colour and one glyph shows both that the model retrieved it and what GEO's free text calls it.

**Map → retrieval.** Clicking an OSDR point offers "Retrieve its Earth analogs", linking to `/?q=<sample_id>`. A URL parameter rather than a store mutation, so it is a real link that can be opened in a new tab, bookmarked, or pasted to a colleague.

### Search is 18x faster in the interface

GEO/PubMed enrichment was on by default and cost a network round trip per hit. The cached path already delivers series, title, source name, characteristics and tissue locally, so what enrichment still adds is study abstracts and publications - text most searches never open.

It is off by default now, and the two places that need the text fetch it themselves: the inspector for the one hit you open, and the AI panel for all of them before it writes. Measured in a browser, same query: **10.9 s → 0.6 s**.

### Defects found and fixed this session

1. **The status banner announced cached results as "real demo script output".**
   `run_search` special-cased only `mode == "precomputed"`, so the new path fell through to the else branch.
   The interface was asserting something untrue about how the answer was made.
2. **Five Dash component tokens were defined in both stylesheets with different values**, so whichever file sorted later silently decided how the *other* view's controls rendered on hover.
   One token layer now, with a test that no token is defined twice.
3. **`.app-header-chip` had no CSS rule anywhere** and the "Beta" tag was rendering as plain body text.
   Found by widening the classname check to cover the retrieval view; it had only ever checked the map's.
4. **The retrieval view carried two `hits-store` components.**
   Dash only validates ids in the *initial* layout, so this stayed invisible until the shell began serving views there.
   A test now checks each view for duplicate ids directly.
5. **`.app-root` declared `height: 100vh` under a header**, and `#page-content` was not a flex container, so the view collapsed to content height and left a band of bare canvas.
6. **The picker offered 71 samples that cannot be retrieved at all** - see the correction above. Now disabled with the reason, and the picker never defaults to a disabled option.
7. **Clicking a hit faded every other node in the retrieval network.** `build_network_figure` set `clickmode="event+select"`, so Plotly applied selection styling on each click and inspecting one result made the rest look dismissed. There is no selection feature in that graph; `clickmode="event"` fires `clickData` just as well. Found by looking hard at a screenshot taken for the README.
8. **The inspector's on-demand enrichment could never fire on a cached hit.** It asked whether any of `gse`/`title`/`geo_summary`/`pubmed_ids` had content, a fair proxy when a hit arrived either fully enriched or entirely bare. The cached path always fills `gse` and `title`, so the test passed for every hit and the abstract was never fetched. It now tests the study-context fields specifically.

### Found by an adversarial review of the day's work

A judged, verified review of the whole merge (5 dimensions, every finding refuted or confirmed by a second agent) caught defects the tests and my own passes had missed:

9. **The retrieval-tier classifier mislabelled 717 dead samples as slow.** `sample_tier` checked only whether a sample's name is a column in its counts matrix, but `demo_osdr_top5.py` first filters to rows with a recorded spaceflight value. 733 of the 788 unavailable samples fail that filter, so the true tiers are 2,108 cached / 0 subprocess / 788 unavailable. The number was wrong three times before it was right; the correction blocks above record all three.
10. **The inspector dropped 10 of the fields it fetched.** An on-demand NCBI fetch returns platform, entry type, release date, FTP link and the whole Publication section as `_biopython` columns the panel renders, but the merge back kept only columns the cached schema already had, which is none of those ten. It now adds a missing column before writing it.
11. **The retrieval network's edge width encoded rank, not similarity.** A min-max rescale drew the thinnest hit at 1.5 px and the thickest at 8 px whatever the scores were, so a 0.0016 spread looked as dramatic as a 0.4 one while the legend said "similarity score". Now mapped onto a fixed [0.90, 1.0] domain.
12. **The 3-D overlay crashed the figure callback.** `Scatter3d` rejects `star` and `cliponaxis` outright, so opening 3-D with a retrieval showing returned a 500 and left the stale 2-D figure up. The overlay had no test and the browser check never opened that state. Six tests cover it now.
13. **The header overstated retrievability by 55.** "Eligible OSDR samples: 2,163" counted samples the picker disables; it now counts the 2,108 that are actually retrievable, which is also the OSDR points on the map. Relabelled "Retrievable".
14. **A pasted `/?q=` deep link did nothing on cold load**, working only when followed from a live map. Handled at layout-build time now via `layout._initial_study`.
15. **The fix for 14 shipped a regression** that emptied both dropdowns on any load, live on `main` for three commits. Caught only in the final end-to-end pass, because the callback graph stayed valid - a working callback graph is not a working app. Live navigation is a callback (with `prevent_initial_call`); cold load is handled at layout-build time.

Plus a sweep of stale documentation numbers across all six docs: build time (~50 min to 10.5), test totals, browser checks (27 to 29), the top-5 cosine span (0.0041 was the top-20 span; the top-5 is 0.0016), tissue Unknown (839 unresolved against 882 total on the map), the memmap-never-opened claim (true of the map view, false of the retrieval view since the cached path opens it), and the two design docs that still described two separate apps.

The lesson worth keeping: the interface-honesty standard is easy to violate by accident.
Three of these - the tier count, the edge width, the header count - were the interface quietly asserting something the data did not support, and each looked fine until it was measured against the data it claimed to describe.

## densMAP: measured at full corpus scale, and rejected (2026-07-22)

Next-step item 11 is answered.
densMAP's rejection in the 2026-07-21 evaluation rested on `umap-learn` refusing to `.transform()` into a densMAP embedding, which was fatal under the landmark pattern and irrelevant once every point is fit directly.
So it was rebuilt at full scale: `build_projections.py --densmap`, `dens_lambda 0.5`, the same k-NN graph settings as the shipped build, 716 s for the 2-D fit and 812 s for the 3-D.

Scored by `validate_artifacts.py --quality --compare` on the same 60,000-point sample and the same nulls as the shipped coordinates:

| coords | 15-NN recall | 25-NN tissue purity | share of recoverable structure |
| --- | --- | --- | --- |
| umap2 **shipped** | **0.3955** | **0.5838** | **92.3%** |
| umap2 densMAP | 0.2321 | 0.5347 | 83.4% |
| umap3 **shipped** | **0.4596** | **0.6169** | **98.2%** |
| umap3 densMAP | 0.3389 | 0.5996 | 95.1% |

**densMAP loses on both metrics in both dimensionalities**: local fidelity -41.3% in 2-D and -26.3% in 3-D, tissue purity -8.4% and -2.8%.

The result worth recording is not the verdict but the size of the error in the estimate.
The 60,000-point evaluation predicted a local-fidelity cost of about 9% (0.377 to 0.344) and a tissue cost of about 4%.
At 942,563 points the local cost is **4.6x larger** than that prediction.
A method comparison run on a subsample is evidence about the subsample; the ranking it produces does not transfer to a corpus fifteen times the size, and this one did not.

densMAP's one advantage - density fidelity 0.441 to 0.739, measured at 60k - is real and is not enough.
Local fidelity is the property the map exists for: it is what makes "these points are near each other" mean anything.
Trading 41% of it for an honest impression of cluster density is the wrong trade for this instrument.

`--densmap` stays in `build_projections.py` so the measurement is repeatable, and nothing in `cache/` changed.

## Current status: 2026-07-22 - every point drawn, every reduction fit on every point

Two changes this session, both of which came down to the same thing: a cost that had been estimated rather than measured, and was wrong.

**1. The density underlay is gone. The map draws all 942,563 points.**
The raster existed because 940k live WebGL glyphs was assumed to be out of reach, so ~100k were drawn live and a precomputed PNG carried the rest.
Measured: building the figure costs the same at every budget, because the dominant cost is resolving one label array over the full corpus rather than the size of the sample drawn from it, and serializing all 942,563 points takes 0.15 s and 11.3 MB against 0.03 s and 1.3 MB at 100,000.
The default budget is now the whole corpus; 100k / 250k / 500k remain for a lighter view.
Verified in a browser: first interactive frame in **1.3 s** with **942,563 glyphs**, no console errors, budget switches re-rendering in 0.1 to 0.3 s.

**2. PCA and UMAP are both fit on all 942,563 points, in 2-D and 3-D.**
PCA was fit on a 60,000-point subsample; UMAP was a 122,563-point landmark fit with the remaining 819,999 pushed through `.transform()`, which does not lay those points out at all - it places each one by averaging where its landmark neighbours already sit.
The full build takes **10.5 minutes**, which is *faster* than the 15.8-minute landmark build it replaces, because the two `.transform()` passes (404 s and 467 s) are gone.
The "a direct 940k fit is hours" claim that shaped the entire first design was never measured.

Measured effect, by `validate_artifacts.py --quality --compare` against the saved landmark coordinates on one 60,000-point sample: **15-NN recall +8.1% in 2-D and +7.1% in 3-D**, tissue purity -1.5% and +1.5%.
So the full fit buys local fidelity and leaves biological fidelity where it was.
PCA barely moved at all (PC1 correlates 0.999998 with the subsampled fit), and that is recorded as a negative result: the exact fit is kept because it costs 4.5 s and removes an approximation, not because it changed the picture.

- `precompute/build_projections.py` ran end to end in ~10.5 min, rc=0: exact PCA 4.5 s, k-NN graph 59 s, UMAP-2d 251 s, UMAP-3d 251 s.
- `validate_artifacts.py --mixing --quality` passes, with the one documented cross-corpus batch-effect warning (54x, unchanged - it is a property of the 512-d space, not of the projection).
- **160 tests pass in about 1.1 s**, up from 144.
- The live cache is 217.8 MB, of which the app opens 80.8 MB.

### Three things this session found that were not the task

- **UMAP's spectral init cannot run on this corpus at all.**
  `_spectral_layout` sizes its Lanczos basis as `max(2k+1, sqrt(n))`, which at n = 942,563 is 970, so `eigsh` allocates a 942,563 x 970 float64 basis: **7.31 GB**.
  The first full-corpus attempt drove the machine into 7.6 GB of swap and made no progress in 25 minutes before it was killed.
  Passing the exact PCA coordinates as `init` instead took the 2-D fit to 251 s.
  This is the single change that made the whole thing viable.
- **The memoized colour plan was going to cost 1.4 GB.**
  Caching the per-point category array is what keeps a zoom or a budget change cheap now that they redraw the whole corpus, but under pandas 3.0 `.to_numpy()` on a string Series materializes a *fresh* Python `str` per element: 942,563 distinct objects to express 13 distinct values, measured at 127.5 MB per colour-by.
  Storing `int16` legend slots instead is 1.9 MB, and a warm full-corpus figure went from 1.33 s to 0.06 s because category selection became a vectorized integer compare rather than 942,563 string comparisons.
- **UMAP writes into the k-NN arrays it is given.**
  `fit()` assigns them through without copying and then writes into them in place to disconnect far neighbours (`umap_.py:2647-2654`), so the 2-D and 3-D fits sharing one graph would have let the first quietly edit the second one's input.
  Each fit now gets its own copy.

## Session 2026-07-21 - built, colored by real biology on both corpora, and tested

The full offline pipeline has run to completion on real data, and the app has been redesigned around one question the first build got wrong: what should the map show for the corpus the selected color-by does not describe.

`cache/` holds the real 942,563-point manifold: 940,455 ARCHS4 (510,709 human, 429,746 mouse) plus 2,108 OSDR.

- `embed_osdr.py` finished 2026-07-21 08:45:51 after ~11.3 h, all 2,108 samples, gene-digest gate passed.
  Realized rate was ~10 s/sample in fast stretches, degrading to ~49 s/sample between 05:44 and 08:26 under machine contention, so the original ~6.5 s/sample estimate was optimistic.
- `build_projections.py` ran 08:45:57 to 08:51:44, **5 min 47 s**, rc=0.
  The 30-90 min estimate in `REFERENCE.md` was wrong by an order of magnitude; measured per-stage timings are now recorded there.
  Two of those stages have since been deleted, so the same build is now a **291 s** job.
- `fetch_archs4_meta.py` ran in **33.7 s** over 39 requests and about 216 MB, resolving **99.911%** of all 940,455 accessions.
- `precompute/validate_artifacts.py --mixing` passes every structural and invariant check, with one substantive warning: the cross-corpus batch effect (see Notes and risks).
- **144 tests pass in about 0.55 s** against a hermetic synthetic corpus.

### What is done

- **Phase 0 scaffold**: package skeleton, path configuration with `BRIDGE_RNA_ROOT` / `MANIFOLD_CACHE_DIR` overrides, LFS-pointer preflight.
- **Phase 1 OSDR embeddings**: `embed_osdr.py`, gene-digest gated, resumable, with a cached expression stage. **Complete.**
  Preprocessing proven bit-for-bit identical to Bridge RNA's single-sample path.
- **Phase 2/4 projections**: `build_projections.py` writes PCA-2/3, landmark UMAP-2/3, the identity table, the ARCHS4 accession sidecar, and the density rasters. **Complete.**
  (Superseded 2026-07-22: both reductions are now fit on the full corpus and there are no density rasters.)
- **Phase 3 interactive plot**: layered renderer (density underlay, stratified ARCHS4 cloud, OSDR overlay), layer toggles, point budget, viewport level-of-detail.
  (Superseded 2026-07-22: no underlay, and the budget defaults to every point.)
- **Phase 5 coloring both corpora**: the ARCHS4 GEO metadata join, the shared tissue vocabulary, and the coverage-aware color-by registry that replaced the renderer's per-key branching.
- **Phase 6 polish**: searchable legend, theme-matched Dash 4 controls, hover cards, 3D, honest empty and degraded states.
- **Tests**: `tests/` with a synthetic corpus built from known latent clusters plus a synthetic `archs4_metadata.parquet` written in ARCHS4's free-text register and mapped through the real canonicalizer, so the tissue vocabulary is tested against GEO-shaped strings rather than against its own rules.

### Removed in this session, and not to be reintroduced

**The lasso selection tool and its 512-d statistical readout are gone in their entirety**, at Josh's explicit request.
Deleted: `manifold/coherence.py` (450 lines), `tests/test_coherence.py` (431 lines), the right-hand readout column in `layout.py`, the `selectedData` callback and every helper behind it in `callbacks.py`, the vector/moment/index loaders in `data.py`, and the readout and lasso-marquee sections of `assets/manifold.css`.
`dragmode` is now `pan`, and the graph config removes **both** `select2d` and `lasso2d` (the old config removed only `select2d`, so the lasso button was in fact still on the modebar).

Consequences, all of them verified:

- `build_projections.py` no longer builds `cache/joint_cosine.hnsw` (2.07 GB) or `cache/population_moments.npz` (4.2 MB), and its `--skip-hnsw` flag is gone.
- `requirements.txt` dropped `hnswlib` and `scipy` and added `requests`. The serving app's dependency surface is now `dash`, `plotly`, `numpy`, `pandas`, `pyarrow`, and nothing scientific.
- The live cache fell from about 2.3 GB to a measured **219.2 MB**, of which the app opens **82.3 MB**. (Both dead files have since been deleted, along with the density rasters; the cache now measures 217.8 MB with 80.8 MB opened.)
- The serving app no longer opens the 963 MB ARCHS4 memmap at all, so `BRIDGE_RNA_ROOT` is needed to *build* the cache and not to *run* the app.
- `validate_artifacts.py --mixing` used to load the ANN index.
  It now computes the **exact** top-51 neighbours of each of the 2,108 OSDR samples by streaming the memmap in 50,000-row blocks and merging a running top-k (`_osdr_neighbours`), which costs 10.3 s warm.
  That is why the index could be deleted.
  The mixing check itself is unchanged and is **not** a lasso feature: it is the honesty check behind the app's premise and must keep working.
- `manifold/preflight.APP_REQUIRED` was wrong in both directions and is fixed. It demanded the ARCHS4 memmap, `sample_locations.parquet` and the OSDR embeddings, none of which the app opens, while omitting `cache/points_meta.parquet`, which `layout.control_rail()` reads *first* through `data.counts()` - so a missing identity table passed preflight and then crashed during startup.

The test suite went 103 -> 144 tests and 4.54 s -> 0.55 s; the fixture no longer builds an ANN index, which was 43% of the old wall clock.

### The headline: ARCHS4 can now be colored by real biology

The problem: the app had about ten color-bys for the 2,108 OSDR samples and exactly one (species) for the 940,455 ARCHS4 samples.
Choosing any OSDR field painted 99.8% of the map one flat grey, which on a scientific plot reads as "ARCHS4 was measured and has no structure here".
A "Tissue (ARCHS4)" option existed but required the ARCHS4 gene HDF5 files, 62.3 GB human plus 50.7 GB mouse, which were never downloaded, so it had never once worked.

Three pieces fixed it.

1. **`precompute/fetch_archs4_meta.py`, rewritten around the Maayan Lab sigpy JSON API.**
   `POST https://maayanlab.cloud/sigpy/meta/samplemeta` with `{"species": ..., "samples": [...]}` returns per-GSM `{series, title, source, characteristics}` in bulk.
   Measured by running it: 33.7 s, 39 requests, ~216 MB, 99.911% of all 940,455 accessions (human 99.851%, mouse 99.982%).
   Output is `cache/archs4_metadata.parquet`, 940,455 rows, 32.5 MB, 51,284 distinct GEO series.
   Reading the same fields out of the remote gene HDF5 over range requests works but costs ~5 min and ~272 MB **per field**; downloading the files is 113 GB.
   The 839 unresolved samples are not GEO withdrawals - they are present in the release-matched v2.5 metadata and absent from the newer v2.latest the API serves, which disproves the "ARCHS4 releases are append-only" assumption. They get tissue `Unknown` rather than being dropped or guessed at.
2. **`manifold/tissue.py`, one tissue vocabulary shared by both corpora.**
   40 ordered keyword rules, first match wins, producing 37 distinct buckets plus `Other` and `Unknown`.
   All 48 OSDR raw values land in a named bucket, and 851,881 of 940,455 ARCHS4 samples (**90.6%**) do too, so the Tissue color-by covers **942,563 of 942,563 points**.
3. **`manifold/colorby.py`, the coverage-aware registry.**
   Coverage is a declared, first-class property: each `ColorBy` states its scope, its resolver, an optional hint, and an optional `(predicate, fix-hint)` pair for an artifact it needs, and `covers()` reports what it can color right now on this machine.
   That one fact drives the menu order, the disabled state, the coverage readout under the control, and what the renderer does.

The interface consequences are the point of the exercise: the menu lists whole-map fields first with their scope attached, a field with no data is shown *disabled* with the command that enables it rather than hidden, a coverage bar and an exact point count sit under the control, and **the renderer never paints a uniform grey glyph cloud** - a corpus a field does not describe is carried by the density raster, or by a deliberately faint context cloud at 0.35 opacity when there is no raster (3D, or the underlay switched off).

Tissue was then validated as biology rather than as batch, to the same standard every rejected candidate was held to: 25-NN label purity **0.8142** against a permuted null of **0.0501**, surviving both a batch control and a depth control at **0.7058**.

### Corrections to earlier assumptions

- **Corpus size.**
  The OSDR corpus is **2,163 eligible / 2,108 embedded**, not 2,896. 2,896 is the unfiltered TSV row count; 733 rows have no spaceflight factor and are excluded by the Bridge RNA filter Josh chose to match, and 55 more name a counts column that does not exist.
  All docs corrected.
- **Environment.** The versions in `REFERENCE.md` had drifted: pandas 3.0, dash 4.4, plotly 6.8, numpy 2.4, torch 2.12. Three of those releases changed behaviour the code depends on (see `REFERENCE.md` section 5).
- **datashader is not used.**
  The density raster is a numpy 2D histogram plus Pillow.
  Fewer fragile dependencies, and it is trivially fast at this scale.
- **MPS is not viable** for this model, and chunking does not help. Measured and documented.
- **The ARCHS4 HDF5 download was never necessary.**
  It had been the plan for the entire first build and had never been executed once.
  The API route returns the same fields three orders of magnitude cheaper.

## Decisions log

- **No on-demand statistics.**
  The map is read, not queried.
  A statistic computed from a screen region would be a number read off distorted UMAP pixels, and the selection readout was the app's largest source of complexity in service of a question the map answers qualitatively.
- **Coverage is a declared property, not a per-branch decision.**
  Every field states which corpora it can color right now; the menu, the coverage readout, and the renderer all read that one declaration.
  The alternative is what the first build did, and 99.8% of the map turned flat grey with nothing in the interface admitting it.
- **One shared tissue vocabulary rather than two tissue fields.** Two separate "Tissue" color-bys would each leave the other corpus grey, which is the grey-map failure by another route.
- **The tissue mapping is auditable keyword rules, not learned.** It fails towards "Other" rather than towards a confident guess; on a plot people read biology off, an honestly empty label beats a wrong one.
- **`Unknown` and `Other` stay distinct, and weak results are ranked.** Nothing recorded is not the same fact as recorded-but-unplaceable, and without the ranking an early unplaceable field pinned the answer to "Other" and blocked a later field that did identify the sample.
- **One palette across both corpora.**
  Categories are ranked once over the whole covered population, so a liver in GEO and a liver in OSDR share a color; ranking per layer silently gave one category two colors.
  Legend counts are whole-corpus counts, so they do not move with the point budget or the zoom.
- **The availability predicate is `data.archs4_metadata_available` itself**, never a path re-derived inside the registry. A second source of truth for the same file was a real bug; a test now pins it.
- The seven OSDR control arms stay distinct; the binary Flight-vs-Ground contrast is a separate derived field. Rationale: basal and vivarium controls are different experiments, and merging them erases real structure.
- L2-normalize before any reduction. Rationale: raw vectors carry a 4x magnitude spread that dominates PC1 (57.8% before normalization, 40.9% after).
- UMAP is offline only, via landmark fit then transform. Rationale: a direct 940k fit is hours and risks memory blowup.
- Standalone app importing Bridge RNA functions, not edits to the 2,470-line retrieval app. Rationale: isolation without losing the shared instrument feel.
- Batch structure is made visible, not corrected. The measured 54x tissue-controlled cross-corpus effect is stated on the control rail, always, rather than inside anything the user has to trigger.
- OSDR embedded in fp32 on CPU. Rationale: fidelity baseline, and measurement showed no faster option exists on this machine.
- Dash components are themed by remapping Dash 4's own `--Dash-*` design tokens rather than by overriding each component's rules. Rationale: one mapping themes every current and future Dash component; per-component overrides are a specificity war that silently rots on upgrade.

## Decisions from Josh

1. **2026-07-21: remove the lasso tool completely**, from the implementation and from every document. Done; the removal is recorded as history only, in `IMPLEMENTATION.md` section 1 and section 8.
2. **2026-07-21: never end up with a grey map.** This is what the coverage-aware registry, the shared tissue vocabulary, and the density fallback exist for.
3. 2026-07-20, ARCHS4 tissue coloring: FETCH NOW for v1. Delivered, and better than scoped - the API route removed the HDF5 blocker entirely rather than shipping behind a graceful degrade.
4. 2026-07-20, OSDR scope: MATCH the Bridge RNA filter (mouse + spaceflight factor). Honored - this is what yields 2,163 rather than 2,896.
5. 2026-07-20, batch handling: EXPOSE AND GUARD only. No correction, not even as a toggle.
6. 2026-07-20, environment: SHARE the Bridge RNA venv. Done; `requirements.txt` records the verified versions and splits serving from precompute.

## Color-by candidates that were built or tested and then rejected

Recorded with their evidence so nobody re-proposes them.
Full write-ups in `IMPLEMENTATION.md` section 7.5 and `REFERENCE.md` section 11.

- **Cosine similarity to an OSDR reference** (mean / flight / ground centroid, and a flight-minus-ground "spaceflight-likeness" axis). One field wearing four names, pairwise r 0.996-1.000. The interesting axis correlates r = -0.990 with PC1 and r = -0.779 with the raw L2 norm, and PC1 is a transcriptome-concentration axis, so the candidate measured concentration and called it resemblance to spaceflight. 1 in 10 random flight/ground relabelings beat it on spatial structure, 46.5% under a within-study permutation.
- **kNN tissue-label transfer from OSDR to ARCHS4.** Median best-match cosine 0.964 with 100% of points above 0.7, so no confidence threshold discriminates anything, and the winner beats the runner-up by a median of 0.00089 cosine. 54% of the targets are human samples that would have received mouse labels.
- **Unsupervised k-means cluster id (k=24).**
  Built, run on the real corpus, measured, then deleted along with its precompute stage. 81.9% of the label is recoverable from the 2-D UMAP coordinates alone (15-NN over a 120k sample, against a 12.4% majority-class baseline); a structure-free 24-cell Voronoi null reproduced its spatial coherence to within 1.5 points; seed-to-seed ARI ~0.45; 81% species-pure; explains 80.7% of the raw-L2-norm variance.
  A comment in `manifold/colorby.py` records the decision where someone would add it back.
- **Local UMAP density.** Redundant with the raster already drawn underneath.
  (That raster was removed on 2026-07-22, so this rejection no longer holds either. With every point now drawn live, glyph crowding is itself the density readout, which is a different argument and a weaker one.)
- **PC1-3.** Free but redundant with the axes on screen.
- **GEO series (GSE).** 51,284 distinct values, so a Top-11 legend would color ~3% of the map and dump the rest in "Other".
  Also a pure batch label (333x lift).
  Kept in the parquet for provenance, not offered as a color.

**Methodological note.**
Spatial eta-squared is not evidence: 30 arbitrary random directions in 512-d score 0.874 +/- 0.025 on this UMAP, because the UMAP was fit on those same vectors.
Judge a candidate against a structure-free null of the same *form*, and check whether it is recoverable from the coordinates or from depth.

## Defects found and fixed

Found by adversarial audit, browser-driven testing, and by running against the real corpus. Each was verified before being fixed.

**Still-current code:**

1. The plot occupied 450 px of an ~890 px pane - `dcc.Loading`'s wrapper divs broke the `height: 100%` chain.
2. Segmented controls had no selected state and the dropdown was entirely unstyled: Dash 4 rewrote both components' DOM and class names.
3. The legend search box was inert - no callback read it.
4. The ARCHS4 background cloud showed a hover label despite `hoverinfo="skip"`, because a `hovertemplate` overrides it.
5. pandas 3.0 leaves NA through `astype(str)`, so a phantom NA category reached the legend. The same trap appears in `fetch_archs4_meta.first_series`, where unresolved accessions arrive as float NaN and `value or ""` does not catch them because NaN is truthy; without the explicit isna guard they became the literal string `"nan"`, read as a real GSE, and overstated metadata coverage to a clean 100%.
6. 55 samples were dropped silently during preprocessing; now reported.
7. The expression cache could never hit (it compared eligible keys against kept keys), and resume was keyed on row count alone.
8. The gene-digest gate was skipped on the expression-cache path; the digest is now part of the cache key.
9. **The density ramp used 0.78% of its range.**
   `render_density` normalized `log1p(counts)` by the global max.
   Real occupancy is heavy-tailed - median occupied bin holds 2 points, max 638 - so dividing by the max crushed everything into the bottom of the scale.
   Only 0.78% of occupied bins cleared the 0.5 threshold where the navy-to-teal ramp turns teal, and alpha saturated at 0.4545, *before* that turn, so the densest cores were indistinguishable from merely-busy ones.
   Measured on the raster: 8 pixels total in the teal half.
   Fixed by normalizing against the 99.5th percentile of occupied bins (`DENSITY_CLIP_PCT`) and ramping alpha across the same span with a visibility floor (`DENSITY_ALPHA_FLOOR`).
   Teal-half pixels went 8 -> 2,377; mean occupied colour lifted RGB (21,50,82) -> (26,71,108).
   Filament structure that was a flat wash now reads.
   Added `build_projections.py --density-only` so ramp changes re-render from cached coordinates in seconds instead of repeating the projection build.
10. **`APP_REQUIRED` omitted `points_meta.parquet`**, which `layout.control_rail()` reads first, so a bare cache passed preflight and crashed during startup. It also demanded three artifacts the app never opens.
11. **The renderer ranked categories per layer**, so a category could take two different colors in one figure. Categories are now ranked once over the whole covered population.
12. **Residual traces were emitted last**, so ~308,000 grey glyphs painted over every colored category and the map read as grey even where it was not. Residual categories are now emitted first, receded to 0.26 opacity and 0.82 size.
13. **`lasso2d` was still on the modebar** after the selection feature was designed away, because the config removed only `select2d`.

**In code that has since been deleted** (kept because the reasoning generalizes):

14. The coherence null was a with-replacement bootstrap over a frozen 20k pool, giving a systematic z-bias growing with selection size. Rewritten analytically, then removed with the feature.
15. The lasso never produced a selection: plotly 6 serializes numpy `customdata` as base64 and Dash's event filter indexes the user data, so `customdata` arrived at the server as nothing. The plain-list convention that fixed it still stands for the OSDR hover.
16. The verdict could print "Coherent" next to a z and p saying the selection was looser than a matched random draw. The general lesson survives the feature: a summary sentence must be derived from the same statistics it sits beside, not chosen independently of them.

## Next steps

0. **From the design panel, not yet built.** A judged panel of four independent UI designs was run before this session's interface work; its spec is larger than what was built. The parts deliberately left for later, each with the reason:
   - **The retrieval view showing the manifold neighbourhood around the query**, instead of (or beside) the abstract network graph. This is the strongest idea in the spec and the largest change; it needs a second `dcc.Graph` and careful thought about what the network graph is still for.
   - **A full-corpus score histogram.** `_topk_cosine_from_memmap` already materializes all 940,455 scores and discards them one line later, so the data is free. It would show that the top-k sit in a long thin tail: for the OSD-100 query, the corpus median is 0.788 and the top 20 span 0.997 to 0.993.
   - **The agreement readout**, stating per query how much the map's own ordering agrees with the retrieval's. Measured over 40 random queries: overlap between the map's 20 nearest points and the true cosine top-20 is **mean 2.7 of 20, median 0**. The hover already states both ranks per hit; this would state the summary.
   - **An ARCHS4 point probe** on the map, so any point can be inspected rather than only OSDR points and retrieved hits.
   - **Demoting "AI hypothesis" to "AI reading"** and giving the panel dashed, inset chrome so it does not read as an instrument surface.



1. ~~Wait for `embed_osdr.py`~~ **DONE** 2026-07-21 08:45:51, all 2,108 samples.
2. ~~Run `precompute/build_projections.py`~~ **DONE** 2026-07-21 08:51:44, rc=0 in 5 min 47 s.
3. ~~Validate against the Phase 2/4 criteria~~ **DONE**.
   PC1 = 40.9% against the 57.8% pre-normalization figure, so invariant 2 holds.
   Codified as `precompute/validate_artifacts.py`, which exits nonzero on failure.
4. ~~Launch the app on the real corpus~~ **DONE** 2026-07-21, driven headless end to end against the real 942,563-point cache. Zero console errors.
5. ~~Give ARCHS4 a real biological color-by~~ **DONE** 2026-07-21: the sigpy metadata join, the shared tissue vocabulary, and the coverage-aware registry.
6. ~~Remove the lasso tool and its readout~~ **DONE** 2026-07-21, including the artifacts and dependencies that existed only to serve it.
7. ~~Delete the two dead cache files~~ **DONE** 2026-07-21. `cache/` went from 2.1 GB to 214 MB; the suite and `validate_artifacts.py` both pass without them.
   Neither was source data, so nothing was lost: both were derived from embeddings that are still intact, and `build_hnsw` / `build_population_moments` are recoverable from commit `3840ab3` if fast approximate kNN is ever wanted for an experiment.
8. ~~Strip the stale `cluster_*` keys from `cache/projection_stats.json`~~ **DONE** 2026-07-21, left behind by the cut k-means build.
9. ~~Re-run the browser checks at the other point budgets and measure frame rate~~ **DONE** 2026-07-22.
   All four tiers are driven headless against the real cache and assert the exact glyph count each produces (102,108 / 252,108 / 502,108 / 942,563), re-rendering in 0.1 to 0.3 s.
   The 3-D cap was re-measured rather than inherited: first paint barely moves with glyph count (1.1 s at 42k, 1.9 s at 402k) but a twelve-step camera drag scales linearly (5.6 s, 10.4 s, 18.5 s, 31.4 s at 42k / 102k / 202k / 402k), so 40,000 stays.
10. ~~Review the *visual* quality of the real UMAP map~~ **DONE** 2026-07-22, at the full 942,563 points rather than a 100k sample. Screenshots taken at the default view, an OSDR-only field, 3-D, PCA, and zoomed.
11. ~~Try densMAP now that it is possible~~ **DONE** 2026-07-22, and **rejected on the evidence**.
    Built at full scale (716 s in 2-D, 812 s in 3-D) and scored against the shipped coordinates.
    It loses on both metrics in both dimensionalities: 15-NN recall -41.3% in 2-D and -26.3% in 3-D, tissue purity -8.4% and -2.8%.
    Full numbers and the methodological lesson - the 60,000-point evaluation underestimated the local-fidelity cost by 4.6x - are in the densMAP section above.
12. Optional: switch the metadata fetch to the versioned metadata-only HDF5 files (`human_meta_v2.5.h5` 311.8 MB, `mouse_meta_v2.5.h5` 350.9 MB) if tissue ever needs to be a build **gate** rather than a color.
    That buys exactly 100.000% release-matched coverage for 663 MB and ~8.5 min, against 216 MB and 35 s.
    Not worth 15x the build time for 0.089% of points on a color.
13. Optional: `precompute/embed_osdr.py --metadata-only` if the metadata harmonization ever changes; it rewrites the parquet without re-embedding.

## How the projection build was chained (2026-07-21, completed)

`build_projections.py` was queued behind the in-flight embed run rather than waited on by hand.
A detached watcher polled the embed PID, verified the run actually succeeded, and only then started the projection build with default parameters.
It fired correctly: embed exited 08:45:51, the gates passed, and the build launched 08:45:57 - a 6-second unattended handoff.

The watcher refused to launch unless all of these held, because `build_projections.py` joins OSDR metadata to embeddings *positionally* and a truncated embedding would silently mislabel every OSDR point rather than fail:

- the embed log contains a `[done] wrote` line (clean completion, not a crash or a kill),
- `osdr_sample_embeddings.float32.npy` and `osdr_metadata.parquet` both exist and are non-empty,
- their row counts agree, the embedding dim is 512, and the values are finite.

That gate is worth rebuilding if this is ever re-run, since the failure it guards against is silent rather than loud.
`build_projections.py` now asserts the same row-count agreement itself before doing any work.

**Preflight verified before queuing** (2026-07-21):

- All inputs resolve and are real data, not Git LFS stubs: the ARCHS4 memmap is 963,025,920 bytes, exactly 940,455 x 512 x 2, matching `embedding_manifest.json`.
- Every import `build_projections.py` needs is installed: numpy 2.4.6, pandas 3.0.3, sklearn 1.9.0, umap 0.5.12, pyarrow 20.0.0, PIL 12.2.0.
- Disk 44 GiB free; RAM 17 GB against a measured peak of roughly 2.5 GB.
- **Full-path smoke test passed** end to end in an isolated `MANIFOLD_CACHE_DIR` with synthetic OSDR embeddings and `--archs4-limit 4000`, exercising IncrementalPCA, PCA transform, density rasters, UMAP 2-d and 3-d, and every parquet write. Exit 0.
  Running the real pipeline against a throwaway cache first is cheap insurance and is worth repeating before any long rebuild.

### Built artifacts in `cache/` (measured on disk 2026-07-21)

Full inventory, with which of them the app opens, is `REFERENCE.md` section 12.

| file | size | contents |
| --- | --- | --- |
| `archs4_metadata.parquet` | 32.51 MB | per-GSM GEO metadata + the canonical tissue bucket |
| `coords_pca3.parquet` / `coords_umap3.parquet` | 13.17 MB each | 3-d coordinates |
| `coords_pca2.parquet` / `coords_umap2.parquet` | 8.78 MB each | 2-d coordinates |
| `archs4_geo.parquet` | 4.63 MB | GEO accessions; the join key for the metadata fetch |
| `points_meta.parquet` | 4.36 MB | dataset / src_index / species_id identity table |
| `osdr_sample_embeddings.float32.npy` | 4.32 MB | the 2,108 x 512 OSDR embeddings |
| `osdr_expression.float32.npy` | 127.87 MB | resume intermediate for the multi-hour embed job |
| `osdr_expression_meta.parquet` | 0.097 MB | its metadata sidecar |
| `osdr_metadata.parquet` | 0.027 MB | OSDR labels, joined positionally |
| `density/pca2.png` / `density/umap2.png` | 0.86 MB / 0.61 MB | density underlays (deleted 2026-07-22) |
| `projection_stats.json` | 2.3 KB | variance profile and raster extents (now 14.4 KB: the full 512-component spectrum, no extents) |

Total live cache **219.2 MB**, of which the serving app opens **82.3 MB**.
`embed_osdr.py` cleaned up its own partial memmap and progress JSON on success, as designed.

`joint_cosine.hnsw` (2,070.4 MB) and `population_moments.npz` (4.2 MB) were deleted on 2026-07-21 once nothing produced or read them, which is what took `cache/` from 2.1 GB to 214 MB.

## Dimensionality-reduction evaluation (2026-07-21)

Question asked: is any method beyond PCA and UMAP worth adding?
Ten methods were fitted on an identical deterministic 60,000-point subsample (57,892 ARCHS4 + all 2,108 OSDR), each fed the PCA-50 the pipeline already builds, and scored against the **original 512-d normalized space** rather than against their own input.
The scoring code and every embedding are in the session scratchpad; the metrics are kNN recall at k=15 (local), Spearman rho of pairwise distances (global), Spearman rho of local density (density honesty), 25-NN purity of the shared `tissue` label (biological fidelity, permuted null 0.073), and the percentage of ARCHS4 points sharing a 100x100 grid bin with any OSDR point.

| method | local | global | density | **tissue** | mix % | fit 60k | out-of-sample |
| --- | --- | --- | --- | --- | --- | --- | --- |
| PCA-2 | 0.037 | **0.849** | 0.419 | 0.179 | 42.9 | 0.2 s | trivial |
| UMAP, shipped settings | 0.377 | 0.113 | 0.441 | 0.636 | 8.9 | 46 s | works |
| UMAP, n_neighbors 15 + cosine on raw 512-d | 0.426 | - | - | 0.646 | - | 26 s | works |
| densMAP, dens_lambda 0.5 | 0.344 | 0.136 | **0.739** | 0.609 | 8.6 | 117 s | **none** |
| PaCMAP | 0.348 | 0.284 | 0.457 | 0.611 | 7.8 | - | works |
| LocalMAP | 0.419 | 0.316 | 0.081 | 0.644 | 5.7 | - | works |
| openTSNE, perplexity 30 | **0.581** | 0.290 | 0.444 | **0.668** | 2.2 | 108 s | works |
| openTSNE, perplexity 200 | 0.484 | 0.281 | 0.596 | 0.650 | 6.8 | 12,756 s | works |
| TriMap | 0.001 | 0.609 | 0.144 | 0.095 | 100.0 | - | - |
| PHATE | 0.237 | 0.225 | -0.050 | 0.435 | 14.7 | - | - |

**The cheapest win is not a new method.** Retuning the existing UMAP to `n_neighbors=15` with `metric="cosine"` on the raw 512-d vectors, instead of `n_neighbors=30` with euclidean on PCA-50, raises local fidelity from 0.380 to 0.426 and tissue purity from 0.630 to 0.646, and runs slightly faster.
The two changes compose and both are far larger than seed noise: three seeds per configuration gave a standard deviation of 0.001 to 0.002 on both metrics, so these are 8 to 37 standard deviations, not luck.
This was the control run deliberately, because shipping a "new method" that is really a parameter change would be embarrassing.

**Applied 2026-07-21.** The retune is shipped and the full corpus was rebuilt with it.
On the real 942,563-point map, 25-NN tissue purity over the 853,989 points with a real tissue bucket went **0.6448 to 0.6756 (+4.8%)** against a 0.0761 permuted null, and the OSDR spread ratio went 0.827 to 0.850.
The build cost roughly tripled, from 347 s to 950 s, entirely in `.transform()`; the landmark fit got slightly faster.
`validate_artifacts.py` passes, 144 tests pass, and the 27 browser checks pass against the rebuilt cache.

**If a third method is added, it is openTSNE at perplexity 30 with PCA initialization.**
**Executed 2026-07-23** - see the entry at the top of this file. It shipped exactly as specified here (openTSNE, perplexity 30, PCA init), but fit directly on all 942,563 points rather than through the landmark transform this paragraph anticipated, since the landmark pattern had already been removed from the pipeline by then.
It is the only candidate that beats UMAP on local fidelity (0.581 against 0.426 for the best UMAP) and on biological fidelity (0.668 against 0.646) at the same time, and its global fidelity is 2.6x UMAP's.
Its out-of-sample transform works and preserves *more* structure than UMAP's on the same test (recall 0.534 against 0.472), so the landmark fit-and-transform pattern the pipeline already uses would carry it to all 942,563 points.
Two honest caveats: t-SNE fills the plane as a disc, so whitespace carries no meaning where UMAP's islands at least suggest separation; and it separates the corpora *more* (2.2% shared bins against 8.9%), which cuts against this tool's premise of showing where spaceflight sits relative to Earth biology.
Perplexity 200 is not an option at 3.5 hours for 60,000 points.

**Rejected, with the number that kills each:**

- **densMAP** raises density fidelity from 0.441 to 0.739, fixing a known UMAP lie, and is free - a flag on a dependency already present.
  It was rejected because `umap-learn` raises `NotImplementedError: Transforming data into an existing embedding not supported for densMAP`, so it could not use the landmark pattern and would have needed a direct 942,563-point fit.
  **That rejection expired on 2026-07-22, and densMAP was then run and rejected again on fresh evidence** - see the "densMAP: measured at full corpus scale, and rejected" section near the top of this file.
  Rebuilt at full scale it loses to the shipped UMAP on both local fidelity (-41% in 2-D) and tissue purity, so it is still not shipped, now for a measured reason rather than an untested one.
- **PaCMAP** and **LocalMAP** buy real global fidelity (0.284 and 0.316 against UMAP's 0.113) but PaCMAP is worse than UMAP on both local structure and tissue purity, and LocalMAP destroys density fidelity (0.081). Neither earns a menu slot.
- **TriMap** collapses. Local fidelity 0.001, tissue purity 0.095 against a 0.073 null, and every point sharing a bin with OSDR - the rendered plot is empty.
- **PHATE** has *negative* density fidelity and produces the crescent it produces when there is no trajectory. It is a tool for developmental data being pointed at a heterogeneous grab-bag of GEO.
- **Keeping PCA is validated.** Its global fidelity of 0.849 is 3x the best neighbour embedding, and no nonlinear method comes close. The two shipped methods really do occupy the two ends. (Three since 2026-07-23; PCA still holds the global end.)

**The open question, now answered (2026-07-21).** The premise was wrong.
The pre-normalization L2 norm is not sequencing depth: the encoder's input is log1p-TPM, which is depth-normalized by construction, and measured against the exact OSDR expression matrix the norm correlates r = +0.987 with the share of expression held by a sample's top 100 genes and r = -0.930 with Shannon entropy.
It is a transcriptome-*concentration* axis, and the tissue ordering is the textbook one: liver 13.57, skeletal muscle 12.92 and heart 12.62 at the top, brain 8.31 and skin 7.84 at the bottom.
So the axis should not be projected out - it is biology, and 26.2% of its variance is explained by tissue identity alone.
Projecting it out does not work in any case: removing the single best-fitting direction moves a probe for it from held-out R^2 0.977 to only 0.975, because the signal is spread across many directions.
L2 normalization stays, for the reason that it removes a redundant encoding of something the direction already carries rather than because it removes an artifact.
Full measurement in `REFERENCE.md` section 4.

## Notes and risks

- **The cross-corpus batch effect is real and measured exactly (2026-07-21).**
  Controlling for both study and tissue, OSDR samples that share neither still neighbour each other **54x above chance** (11.491% observed against 0.21101% expected).
  Tissue is the dominant axis of bulk expression, so biology cannot explain it - this is the fp32/CPU versus bf16/CUDA precision and preprocessing difference.
  This remains load-bearing: cross-corpus distances are not trustworthy at face value.
  The standing caution that used to sit on the control rail was removed from the UI on 2026-07-22 at the user's request (over-explaining microcopy), so the fact now lives in the docs (README, `REFERENCE.md` section 4, `CLAUDE.md`) rather than on the rail.
  Full numbers in `REFERENCE.md` section 4.
  Re-check with `/Users/josh/Bridge-RNA/.venv/bin/python precompute/validate_artifacts.py --mixing`, which warns above 50x.
- The mixing check is the only thing left that opens the memmap, and it is opt-in. Everything else in the serving path reads `cache/` and nothing else.
- 839 ARCHS4 samples (0.089%) carry tissue `Unknown` because the newer release the API serves dropped them.
  They are not guessed at.
  If tissue ever becomes a build gate, switch to the versioned metadata-only HDF5 files and assert 100%.
- UMAP quality at 940k via landmark fit-and-transform ran clean, but *visual* quality on the real map is still unreviewed.
- `tests/` never touches the real data, so the suite stays fast and runs on a machine with neither the memmap nor the checkpoint.


### 2026-09-18 — NASA component cohesion (development worktree only)

Continued the approved black/white/red direction from `9b9cfba`. Replaced routine green completion alerts with neutral summaries without rewriting result/provenance text; separated control, link, focus and scientific color roles; consolidated Dash/native control styling; themed Map overlays, loading and hover; retained the coverage bar's semantic partial state. Removed competing modebar styles and nested dropdown borders. Scientific callbacks and data mappings are unchanged; network markers now match solid legend swatches at full opacity. Evidence: `.lavish/nasa-cohesion/`; validation: 295 tests, 44 workflow browser checks and 9 state checks. See `prototypes/hds/README.md` for source distinctions and known limitations. No deployment or merge.

## 2026-09-18: NASA release packaging

Integrated the existing SFTP-only deployment workflow into the approved NASA worktree, preserving the original checkout. Added exact allowlisted HDS fonts/licenses, the NASA SVG and shared theme styles; binary font hash diffs; and clean-payload HTTP checks for every asset. Prototype/review files remain excluded. All 505 tests pass. Python 3.14 production-lock preflight passes against 940,455 ARCHS4 and 2,108 OSDR samples, with upload/reference cosine 1.00000000. The initial SFTP audit timed out before any transfer; live-server confirmation remains a separate user-run step.

## 2026-09-19: Focused network and Map control refinement

Disabled search only on Map's two-option Color by dropdown using Dash's supported configuration. The single-query network (sample, pooled cohort and upload) now uses a larger white-filled red ring, dark-blue GSM circles, graphite GSE diamonds and neutral edges. Its legend uses matching roles. Hover and inspection emphasize adjacent relationships through scoped SVG classes without redrawing Plotly or altering click data; clean PNG exports keep the base styling. New searches reset emphasis and route navigation reconnects the handlers.

The requested brand-color treatment is an app-specific departure from HDS's dataviz guidance. Map tissue/species palettes and the separate comparison A/B/shared encodings remain unchanged. Scientific callbacks, ranking, node identity, coordinates, tooltips and workspace geometry are preserved. All 508 tests and 31 real-data browser checks pass, including keyboard Map selection, retained searches, hover/inspection, export and 1440/1280/390px layouts. Evidence is in `.lavish/network-refinement/`. Runtime packaging includes the new local interaction asset. Deployment follows the SFTP-only process; transfer and confirmed running remain separate records.
