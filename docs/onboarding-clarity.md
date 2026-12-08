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

1. **A welcome card instead of the auto-opening tour.**
   One sentence on what the app does, then four ways in: try an example, search a spaceflight sample, upload my data, explore the map.
   The full tour stays, opened from the card or the header's "How it works" button.
   A short plain-language glossary sits in the card behind a disclosure.
   It opens once on a first visit (same rules as the tour had: after the page draws, never in an automated browser, never after the reader started clicking).
2. **A guided example that runs a real search.**
   "Try an example" loads one soleus muscle sample from a mouse that flew (OSD-714) through the existing `/?q=` deep link and presses Search for the reader.
   Chosen by running it: all 30 matches are skeletal muscle, and the top study is a hindlimb-unloading experiment.
   The example text states only that, not a spaceflight finding (Test 3 in `docs/biology-claims.md` does not support one).
3. **Plain-language labels**, with the technical term kept where a scientist needs it:
   header subtitle, "Spaceflight study (OSDR)", "Spaceflight sample", the header counts.
4. **"How to read these results"**, a short disclosure under the results summary: ranks over scores, what "Same data as" means, where to click next.
5. **Disease labels among the matches.**
   A row under Shared terms counts how many matches carry each disease label, beside the number expected from samples of the same tissue and species across the whole index.
   Labels are the keyword rules audited for `docs/biology-claims.md` (precision 0.82 to 1.00 for disease, 0.74 to 0.86 for controls), copied into `bridge_rna/conditions.py` and precomputed by `precompute/build_conditions.py` into `cache/archs4_conditions.parquet`.
   It is a description, never a test or a per-sample diagnosis: Test 2 measured neighbourhoods, not prediction.
   Without the artifact the row says which command builds it, like every optional artifact.

## Decisions and tradeoffs

- **Welcome card, not a shorter tour.** Onboarding should end in one real result; a slideshow cannot.
- **The example presses the real Search button** (a clientside callback after the deep link settles) rather than a hidden code path, so the example exercises exactly what the reader will use and cannot drift from it.
- **Expected counts are conditioned on the matches' own tissue and species mix.** A raw corpus rate would make every liver result look "enriched" for liver disease.
  Expected = sum over matches of the rate of that label among all index samples of the match's tissue and species.
- **Counts by samples and by series.** One study can deposit dozens of similar samples, so the row also says how many studies the labelled matches come from.
- **Not built:** a Condition column in the table (the table's width thresholds are tested and tight), study titles (not in the local cache), and a "what's different" view for comparisons. Listed as follow-ups.
