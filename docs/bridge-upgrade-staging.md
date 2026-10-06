# Bridge RNA upgrade: staging and release gates

This is an incomplete staging implementation, not a production release. All nine
requested workstreams are tracked. Josh subsequently asked to defer pathway implementation
that depends on missing scoring code or weights, and proceed with available validated data. No NASA transfer or activation was made.

## Run and review

Use the existing environment; no dependency changes are required for this slice:

```sh
BRIDGE_UPGRADE_STAGING=1 .venv/bin/python app.py --port 8065
```

The isolated worktree uses the original checkout's virtual environment. `/compare`
is enabled only with this environment variable. The normal Retrieve and Map routes
remain available. The layout is independent of comparison services and portable
record validation so it can be rearranged after Josh's review.

## Verified baseline

The original comparison report is
`/Users/josh/Bridge-RNA-analysis/2026-10-04-box-361046303309/report.md`.
Its inventory and evidence, rather than the screen recording's summaries, were
used to locate and check sources. `manifests/box-assets.json` pins source versions,
sizes, hashes, destinations and feature roles. Binary downloads remain blocked by
Box MCP's `Tool get_download_url not found` response. A fresh file-permission check
also reports `canDownload: false` for the metadata database. Text-extracted copies are
accepted only when their bytes match Box's size and SHA-1. Originals are untouched.

A fresh permitted SFTP audit found no managed-code drift from server shipment
`20260919T071212Z-94193f3b`, whose source commit is
`17e688aa4b633f540be5025d70fc72f69cbc7480` with a dirty source tree recorded.
Audit receipt: original checkout `.ships/shipments/20261006T001844Z-336c316d/`.
Local baseline `bd31d38` differs in nine managed files, including the ranked
similarity profile. These working local changes are retained. File evidence does
not establish which process is currently serving requests. No remote shell was
opened. The current deployment directory was verified as `/home/ubuntu/fm_viz_new`.

`app.py` builds the Dash application; Gunicorn imports `wsgi:application`.
`bridge_rna/retrieval.py` performs a blockwise normalized float32 cosine scan of
940,455 ARCHS4 rows stored as 512-dimensional float16 vectors. OSDR cached vectors
are float32. There are 2,108 cached OSDR samples and 2,896 catalog samples across
94 studies; 788 catalog samples lack cached embeddings. ARCHS4 global row indices
also identify map points. OSDR identities are `<study>|<sample>`.

The checkpoint remains `checkpoints_performer/r7hnr92k/best_model.pt`:
12 layers, 512 hidden dimensions, 15,165 canonical genes. The canonical gene
digest is `3f887ac8d329dce3c54d26448964904c07a345940cd3d9ebab18dd1f603194c5`.
Existing preprocessing strips mouse Ensembl versions, maps one-to-one orthologs,
sums duplicates, reindexes canonical genes, fills absent genes with zero, converts
counts using mouse exon lengths to TPM, then applies log1p. Scientific assets and
the retrieval model were not replaced by older Box implementations or a human-only
checkpoint. See `CLAUDE.md` for the existing cached, uploaded and cohort pipelines.

## Working staging slice

- Search within subset constrains the eligible corpus before top-k selection.
  Species and existing derived tissue labels are supported. Filter current results
  keeps the prior ranks and scores and does not retrieve replacement matches.
- One to eight individual OSDR samples can be inspected against selected Earth
  matches. The first OSDR sample supplies the retrieval query; every selected
  OSDR sample is separately scored against the same chosen Earth matches.
  There is no study mean or pooled cross-study group.
- Existing GEO source annotations, series labels, derived tissue, stable identity,
  and cosine scores remain aligned. No many-to-many study join is introduced.
- JSON v1 stores identities, filters, score snapshots, annotation eligibility,
  selected comparisons and data/model/application/method fingerprints. A mismatch
  opens the saved snapshot only and disables recomputation through Compare.
- CSV exports selected identities, metadata and full-precision comparison scores.
  The plot camera exports vector SVG. Formula-leading CSV values and headers are
  escaped. Imported files are bounded and schema-validated.
- Each sample needs a stable ID and compatible cached vector. Missing annotations
  are retained and never interpreted as negative findings. This view does not
  claim validated replicate, treatment or flight/ground group eligibility.

## Scientific and data gates still open

| Workstream | Exact dependency and remaining validation |
| --- | --- |
| Rich metadata | Download Box file `2499909479489`, version `2773286356289`, 4,371,132,416 bytes, SHA-1 `b207d54b15a3a21f662cd78407794731fe338c85`. Inspect actual schema, integrity, annotations, sample joins and conflicts before exposing organ/disease/treatment/condition/study filters. Preserve derived tissue separately. Define explicit missing/conflicting annotation eligibility and show counts/reasons. |
| Group comparisons | Validate species, tissue, biological replicate, treatment, arm and study memberships. Document exclusion rules and uncertainty. Do not pool incompatible groups or interpret the individual sample view as study-level evidence. |
| Pathways | The readable table has 4,100 rows: 70 studies, 82 study/tissue combinations, 50 pathways. It describes flight/ground contrasts, not individual sample scores. Obtain original scorer and head weights, encoder hash, gene-set release, preprocessing and bootstrap settings. Forty literal zero p-values and lack of adjusted p-values require method review before significance claims. |
| Sample pathways | The 1,547 NPZ/JSON cache pairs all correspond to samples already in the 2,108 cached set. Binary values and score granularity are unverified. Retrieve them and bind each to the validated scorer before showing high/low scores. |
| Earth pathways and contributions | No validated Earth pathway scores or gene contribution outputs were located. Required: aligned expression inputs, a validated per-sample scorer or contrast method, exact gene-set/species mapping, and a defined attribution calculation with reproducible offline scripts. Gene-set membership alone is not measured contribution. |
| Added spaceflight studies | OSD-684, OSD-867 and OSD-993 appear in presentation material but usable source matrices were not found in the original inventory. Obtain counts/expression plus units, gene IDs, sample metadata, provenance and replicates. Check duplicate identities, canonical order and model compatibility before embedding or changing projections. Current coverage is unchanged. |
| Cancer pathway comparison | TCGA matrices need binary retrieval and case/sample resolution: saved evidence reports 3,481 file IDs, 3,451 sample IDs and 3,116 cases. The raw-file crosswalk is incomplete. Establish compatible gene sets/scales/preprocessing and tissue/study contrasts; use validated ortholog mapping. No general cancer retrieval or checkpoint swap is included. |
| Full staging acceptance | Validate actual metadata joins, group rules, pathway outputs and additions after the above inputs arrive; then rerun all representative workflows, startup, memory, latency and export checks. |

The original pathway postprocessing script's narratives are not scoring-method
validation. Supplied confidence bounds do not establish individual-sample uncertainty.
Unsupported capabilities are explicitly unavailable in staging.

## Evidence and performance

`manifests/baseline.json` records asset fingerprints and three real OSDR baseline
queries. `precompute/validate_upgrade_baseline.py` reproduces the retrieval audit
in `manifests/retrieval-validation.json`. All three unfiltered query rankings and
float32 scores match exactly. Six species subsets have the same top-30 membership
as an independent float64 full-score reference; two have near-tie order changes,
with maximum score error below 1.435e-7. These are documented, not called exact
float64 ordering. Synthetic tests cover empty and all-true masks as well.

Original pytest: 528 passed. Current staging: 552 passed. Local baseline scan
times were approximately 0.806–1.067 seconds; staging warm scans 0.721 and 0.911
seconds, cold scan 3.765 seconds under concurrent local work. Species subsets
0.635–1.226 seconds; validation-process peak RSS 1.652 GiB. These are observations,
not a controlled NASA performance claim. Initial comparison version hashing scans
large assets once per process and adds startup/first-query cost; a signed/versioned
preflight receipt should replace interactive hashing before production release.

Browser checks are in `tests/e2e_comparison_check.py`. The Chrome DevTools wrapper
failed with an undefined pageId, so local Playwright Chromium is used for verification.
Comparison browser checks pass, including two different OSDR studies against two
selected Earth matches and rejection of pending query changes. All 41 upload checks
pass. The broader map/retrieval suite passed 202/205 and the cohort suite 177/178.
A 320px navigation overflow was fixed and separately checked. Scroll-zoom reset
and comparison reframing failures remain under investigation; these are acceptance
failures, not waived checks. A focused scroll-zoom check with a longer settlement
period subsequently restored the viewport correctly, consistent with a timing issue
under heavy resource pressure; the full suite is not thereby considered passed. See `manifests/staging-validation.json`.
Large data stays outside ordinary Git; only code, configuration and manifests are
committed. The ingestion helper checks size, SHA-1, SHA-256 and free-space reserve,
then publishes exclusively without overwriting existing files.

## Release preparation, not authorization to activate

`manifests/release-gates.json` deliberately has `ready: false`. No complete release
can be built until the data/method and acceptance gates above close. Preserve the
NASA Python 3.14 environment and existing runtime lock unless a tested dependency
change is necessary. Local development uses the existing Python 3.11 environment.

Free space reached roughly 4.5 GiB, then fell below 1 GiB during concurrent browser
and upload verification (system swap grew to 8 GiB). About 1.35 GiB of disposable
caches were removed, and duplicate worktree storage reclaimed through independent APFS clones.
The database alone needs 4.07 GiB; the ingestion reserve adds 2 GiB. Device debugging
caches were retained at Josh's request. Allow at least 6.5 GB free before ingestion,
and more for pathway/expression processing. Final server storage and memory budgets
must include old and new compatible data bundles plus activation workspace.

After complete staging review:

1. Pin final application commit, runtime lock, scientific source versions and
   per-file checksums; generate an explicit old/new code and data inventory.
2. Re-run `deploy/ship.py audit`, inspect source/server diffs, run local preflight
   and full scientific/browser acceptance. Update the explicit runtime allowlist
   for new modules only at that point.
3. Extend/test the release transaction for versioned scientific assets before any
   data change. The existing code shipping allowlist is not a data migration plan.
   Transfer through `deploy/ship.py` and permitted SFTP/SCP only into
   `/home/ubuntu/fm_viz_new/.ship/incoming/ID`; never run remote commands as agent.
4. Give the operator the exact generated incoming apply command from
   `docs/deployment.md`, the existing Gunicorn start command and pre/postflight
   checks. Verify checksums, memory headroom, identity alignment and schema before
   stopping production. Verify health, unfiltered/subset results, exports, saved
   restoration and all new supported scientific views after startup.
5. Roll back code and its pinned compatible data together using the reviewed
   transaction/backup. Test interruption recovery and restore before release.
   Use the existing operator-run `recover` path for an interrupted code transaction;
   it must not be assumed to restore future scientific data without tested support.
6. Read the operator's confirm receipt through `deploy/ship.py confirm`. A file
   transfer, successful activation and confirmed running release are separate states.

Do not run these release steps against this incomplete staging slice.
