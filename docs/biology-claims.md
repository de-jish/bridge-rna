# Does Bridge RNA encode disease, and does spaceflight find known Earth biology?

Two experiments measure claims about this tool in its own setting.
The setting is mouse OSDR spaceflight queries and ARCHS4 samples, scored against the 940,455-sample ARCHS4 index with checkpoint r7hnr92k (15,165 genes).
Each claim is measured against a null.
The BRIDGE benchmarks make related claims about the model on GTEx and TCGA; those numbers do not transfer here, which is why this was measured (`docs/benchmark-integration.md`).

Status: **both tests run (2026-12-08).**
Everything above the results section was written and committed before the result it governs was read, except where a paragraph says otherwise.
The label rules were changed once, before any scan, on the evidence of a first audit.
Both versions and both audits are reported below.

## How to reproduce

All commands run from the repository root with the shared venv, and none of them needs torch, a GPU or the network.

```bash
/Users/josh/Bridge-RNA/.venv/bin/python experiments/biology-claims/audit.py --sample   # regenerates the round-2 audit sample
/Users/josh/Bridge-RNA/.venv/bin/python experiments/biology-claims/audit.py            # scores both audit rounds
```

```bash
/Users/josh/Bridge-RNA/.venv/bin/python experiments/biology-claims/scan.py                    # masked scan == app scan, exactly
/Users/josh/Bridge-RNA/.venv/bin/python experiments/biology-claims/test2_disease.py           # Test 2, about 30 minutes
/Users/josh/Bridge-RNA/.venv/bin/python experiments/biology-claims/test3_spaceflight.py --plan  # Test 3 permutation blocks
/Users/josh/Bridge-RNA/.venv/bin/python experiments/biology-claims/test3_spaceflight.py       # Test 3, about an hour
/Users/josh/Bridge-RNA/.venv/bin/python experiments/biology-claims/test3_step2.py             # Test 3 step 2 and leave-one-block-out, about 20 minutes
/Users/josh/Bridge-RNA/.venv/bin/python experiments/biology-claims/test3_trace.py             # post hoc traces: OSD-714 series, step-2 words by pair
```

Neighbour and hit lists are cached in `experiments/biology-claims/.cache/` (git-ignored); every number in this document is in `experiments/biology-claims/outputs/`.

## Test 2: does Bridge RNA separate disease from healthy within a tissue?

### Question

Among samples from one tissue bucket and one species, do a disease sample's nearest neighbours in other GEO series carry disease labels more often than a healthy sample's do?
"Encodes disease" is only a fair claim if the answer is yes *after* tissue, species and study are held out of the comparison.

### Labels

`experiments/biology-claims/labels.py` labels every ARCHS4 sample from its GEO title, source name and characteristics.
It is keyword based and auditable, in the style of `manifold/tissue.py`, and the first matching decision wins.
Six disease families are covered: tumor, neurodegeneration, metabolic (diabetes, obesity, NAFLD and NASH), IBD, fibrosis, and infection.
A sample is labelled disease for one family, control for one family, control for any family (a stated healthy control), or nothing.

The decision order, first decision wins:

1. culture, cell line, organoid, xenograft, iPSC, transfection and named cell lines: no label;
2. NOD mice: no label;
3. key-value controls in characteristics:
   - a family key with a negative or healthy value gives that family's control, never for tumor, unless another family fired;
   - a sample-level "normal" (tissue or sample type) gives the tumor control;
   - a status key (disease, diagnosis, health, clinical, phenotype, classification, state, subject or patient status, subject or patient group, case) with a negative value, or a weak key (condition, group, cohort, outcome, arm) with a healthy value, gives a control for any family;
   - a weak key with a negative value gives the control of the non-tumor family that fired, if no tumor word fired;
4. family-specific control wording (adjacent normal, non-tumor, non-diabetic, lean, non-IBD, uninfected, mock-infected, non-demented, non-fibrotic and similar), unless another family fired;
5. a stated abbreviation as the whole value of a status key (ALS, FTD, HD, T1D, T2D, NASH, NAFLD, UC, CD, IBD, IPF, SSc);
6. a disease word in a characteristics *value* (never a key), the title or the source name;
7. generic control wording (healthy, disease-free, normal tissue, normal donor, histologically normal): a control for any family;
8. otherwise no label.

Model names (APP/PS1, 5xFAD, SOD1-G93A, R6/2, db/db, ob/ob, Akita and others) count as disease unless the text says wild type.
AD and PD were dropped as abbreviations because GEO uses AD for atopic dermatitis as often as for Alzheimer's disease.

#### Version 1 to version 2

Version 1 matched disease words anywhere, including in characteristics keys, so "ibd_disease: Control" became IBD and "pcr test for sars-cov-2: Not" became infection.
Version 2 matches disease words in values only, reads key-value controls, applies the wild-type rule to model names, drops AD and PD, extends the culture and vector lists, and uses sample-level "normal" as the tumor control.
Two further fixes came from reading version-2 output before the second audit, not from any result:
the tumor family was removed from keyed controls, because "metastasis: NO" turned medulloblastomas into controls;
and a bare "status", histology and pathology were removed from the status keys, because "smoking status: no" and "er status: negative" would have turned tumors into controls.
The rules are frozen at version 2 (`labels.VERSION = 2`) for every result in this document.

### Audit

Each audit draws 50 labels per group from organ-bucket samples: one group per disease family, one for "control for any family" and one for family-specific controls.
Round 1 audited version 1 (seed 20261208).
Round 2 audited version 2 on a fresh sample that excludes every round-1 row (seed 20261209).
The judge was the agent that wrote the rules, reading the full GEO text of each row.
That is a weakness: the judgments and their reasons are in `experiments/biology-claims/outputs/label_audit_judged_round*.csv` so that anyone can re-check them.
A disease label is correct when the subject has, or was given, the family's condition; for infection that includes any time after an infection was applied, in vivo or to primary cells.
A control label is correct when the subject is a healthy or disease-free comparator for that family.

| Group | Round 1 precision (v1 rules) | Round 2 precision (v2 rules, frozen) |
| --- | --- | --- |
| tumor | 0.94 | 0.96 |
| neurodegeneration | 0.86 | 0.92 |
| metabolic | 0.94 | 0.98 |
| IBD | 0.90 | 1.00 |
| fibrosis | 0.90 | 0.90 |
| infection | 0.76 | 0.82 |
| control for any family | 0.94 | 0.86 |
| family-specific control | 0.94 | 0.74 |

Round 2 is the precision of the labels the test uses.
Family-specific controls are weakest, and 9 of their 13 errors are infection controls (precision 0.72 over the 32 sampled): a COVID surveillance cohort whose "pcr test for sars-cov-2: Not" sits beside "group: Post", sepsis patients recorded as "covid: Negative", and a malaria-vaccine trial case.
Other systematic version-2 errors: the NYGC ALS Consortium's "Other Neurological Disorders" fire on the consortium's name, "without X" negations are read as X, vehicle and sham arms of induced fibrosis models are read as fibrosis, and an underscore lets "mouse_Organoid_1" past the culture rule.
Version 2 was frozen rather than revised a third time, because a third revision would need a third fresh audit.
Label errors mix the two classes, which pulls the measured separation towards zero, so a positive result is conservative and a negative result is weaker evidence than it looks.

### Design

- **Strata.** A stratum is (tissue bucket, species, family).
  Only organ buckets are used; tumor/cancer, cell line, cultured cells, embryo/stem cell, reference RNA, Other and Unknown are excluded.
  A family's eligible samples are its disease samples and its controls, including the controls for any family.
- **Queries.** Up to 200 disease and 200 control queries per stratum, at most 5 per GEO series, drawn with seed 20261210.
  A stratum is reported on its own when it has at least 20 disease and 20 control queries from at least 5 series each.
- **Neighbours.** The top 10 of all 940,455 ARCHS4 samples, excluding the query's own GEO series and any sample whose plain cosine distance to the query is below 1e-6 (`similarity.IDENTICAL_PROFILE_DISTANCE`, the app's "same data" threshold).
  The scan fetches 30 and keeps the first 10 that survive.
  The scan is a copy of the app's `_topk_cosine_matrix` loop with an own-series mask added, and it must reproduce `_topk_cosine_matrix` exactly with the mask off before any result is used.
- **Metric.** A neighbour counts when it is in the query's tissue bucket and species and is eligible for the family.
  For each query, the disease share is the fraction of its counted neighbours that are disease; a query with no counted neighbour is dropped and the coverage is reported.
  P_DD is the mean disease share over disease queries, P_HD the same over control queries, and Δ = P_DD − P_HD.
  Balanced agreement is 0.5 + Δ / 2.
  Pooled Δ per family is the mean of stratum Δs weighted by min(disease queries, control queries).
- **Null 1, sample level.** Permute disease and control labels among all eligible samples within each (tissue, species) stratum, queries included, 1,000 times, and recompute pooled Δ.
- **Null 2, series level.** Labels cluster by series, so null 1 can be beaten by study structure alone.
  Within each stratum, permute the series' disease fractions among the series, then draw each sample's label as Bernoulli of its series' fraction, 1,000 times.
- **Uncertainty.** A 95% interval for pooled Δ from a bootstrap over query series (1,000 resamples), and the number of distinct query series.
- **Tissue inflation control.** The same metric with neighbours counted from any organ bucket of the same species, with null 1 permuting within species only.
  The gap between this and the within-tissue result is how much tissue inflates a naive disease claim.
- **Scorings.** Whitened similarity (the app's default) is primary; plain cosine is reported beside it.

### Decision rule

A family **passes** under a scoring when all of these hold for its pooled result:

- p < 0.001 under both nulls (with 1,000 permutations, p = (1 + exceedances) / 1,001);
- excess Δ, the observed Δ minus the mean of null 2, is at least 0.10;
- at least 50 disease and 50 control queries with a counted neighbour, each from at least 10 series.

The verdict uses whitened scoring.
"Bridge RNA separates disease from healthy within a tissue" may be said in general only if at least five of the six families pass.
Otherwise the public sentence names the families that pass and only those.

### Sensitivity added before any Test 2 result was read

"Blood / immune" and "Bone marrow" mix sample types: a disease series of sorted T cells or PBMC can sit beside healthy whole blood from another series in the same bucket.
Neighbours that match on cell type would look like disease agreement and could beat both nulls, because null 2 permutes labels across series but not across sample types.
So a second pooled result per family is computed from the same neighbour lists with those two strata left out (solid organs only).
**The public sentence rests on the solid-organ result**: a family is named only if it passes the rule above on the solid-organ strata as well as on all strata.
Excluding the query's own series does not exclude sibling series from the same lab or patient cohort (SubSeries and re-deposits that are not bit-identical); any family that passes carries that caveat.

## Test 3: does spaceflight find known Earth biology, then anything new?

### Question

When the app pools a spaceflight cohort the way it does for a user, are the flight cohort's ARCHS4 matches richer than its ground cohort's matches in GEO studies of the biology spaceflight is known to cause on Earth: disuse and muscle atrophy, bone loss, and radiation?
Only if that positive control works is it worth asking what else flight matches have that ground matches do not.

### Pairs

A pair is one (study, organ) cohort from `bridge_rna.cohorts.build_cohorts()` that has both a "Space Flight" and a "Ground Control" arm.
Vivarium, Basal and rerun arms are not used.
There are 79 such pairs; the "Cells" cohort of OSD-426 is excluded because it is not a tissue.
Each arm is pooled exactly as the app does (`cohorts.cohort_query_vector`: L2-normalise each member, then average), technical replicates included.

- **Muscle group (13 pairs):** OSD-99 EDL, OSD-101 gastrocnemius, OSD-103 quadriceps, OSD-104 soleus, OSD-105 tibialis anterior, OSD-419 gastrocnemius (RR-1); OSD-576 tibialis anterior, OSD-665 EDL, OSD-666 quadriceps, OSD-770 soleus (RR-23); OSD-326 and OSD-401 gastrocnemius and quadriceps; OSD-714 soleus.
- **Bone group (3 pairs):** OSD-457 mandible and temporal bone, OSD-690 bone marrow.
- **Radiation (78 pairs):** every pair, because radiation reaches every tissue.

### Term sets, fixed before any retrieval

Matched case-insensitively against each hit sample's title, source name and characteristics.

- **disuse:** hindlimb (or hind-limb, hind limb) unloading or suspension; tail suspension; unloading or unloaded; disuse; bed rest; immobilisation or immobilization; cast immobilisation; denervation or denervated; simulated microgravity.
- **atrophy:** atrophy or atrophic; cachexia or cachectic; sarcopenia or sarcopenic; muscle wasting.
- **aging:** aged; aging or ageing; old mice, rats or animals; geriatric; elderly; an age of 18 to 36 months.
- **bone:** hindlimb unloading or suspension; unloading; disuse; osteoporosis or osteoporotic; ovariectomy, ovariectomized or OVX; bone loss; osteopenia.
- **radiation:** irradiation or irradiated; radiation; gamma ray; proton (not "proton pump"); heavy ion; HZE; a dose in Gy or cGy; 56Fe or iron ion; carbon ion; X-ray; radiotherapy; ionizing.

The muscle group is tested against disuse, atrophy and aging, the bone group against bone, and every pair against radiation.
The exact regular expressions are in `experiments/biology-claims/terms.py`, committed with this document.

### Hits

- Each arm retrieves 1,500 ARCHS4 samples and keeps the top 1,000 after exclusions; k = 100 and k = 1,000 are both reported.
- **OSDR data in GEO.** Any ARCHS4 sample within plain cosine distance 1e-6 of any OSDR sample is the same data, and its whole series is excluded from every arm's hits.
- **Spaceflight wording.** The primary analysis also excludes every series with a sample whose text mentions spaceflight, space flight, the ISS or International Space Station, Rodent Research, GeneLab, STS, the shuttle, Bion, flight, FLT, or microgravity other than simulated microgravity.
  Matching spaceflight to spaceflight would not be Earth biology.
  The result with those series kept is reported as a secondary analysis.

#### Corrections to the exclusions, made before any Test 3 result was read

The pre-registered 1e-6 rule finds **no** ARCHS4 sample identical to an OSDR sample, and that does not mean OSDR data is absent from GEO.
219 OSDR samples are in ARCHS4 under their own GSM accessions (OSD-401 in GSE178822, OSD-457 in GSE152382, OSD-599 in GSE223803, OSD-686 in GSE240751), at plain cosine distance 0.0004 to 0.014 from their OSDR vectors, because the two corpora were embedded on different hardware in different precisions.
A distance rule cannot find them: every OSDR sample's nearest ARCHS4 neighbour lies at a median distance of 0.0016 (range 0.0002 to 0.025), and most of those neighbours are unrelated GEO studies.
So the OSDR-copy exclusion used is **accession based**: the series of every ARCHS4 sample whose GSM is an OSDR sample name is excluded from every analysis.
All four of those series are already caught by the spaceflight-wording rule, so the primary analysis is unchanged; the analysis that keeps spaceflight series would otherwise have matched OSDR samples to their own GEO copies.
OSD-326 and OSD-714 name their samples by SRA run, which ARCHS4 metadata does not carry, so a GEO copy of either could not be excluded this way.
The result under the pre-registered rule (nothing excluded) is the "keep spaceflight" analysis without this correction and is reported beside it.
The number of arms left with fewer than 1,000 hits after exclusions is reported.

#### Confounded pairs

OSD-288 (spleen) and OSD-289 (thymus) compare C57BL/6J flight animals against C57BL/6CR ground animals, and OSD-289's ground arm comes from only one of its two missions.
A permutation null cannot tell a strain split from a flight split, so the radiation result is also reported without these two pairs, from the same hits and permutations.
OSD-253, OSD-254 and OSD-168 were suspected too and checked: each arm holds the same strains and missions in the same numbers (5, 5, 5 and 5 or 4 per strain and duration; 10 RR-1 and 4 RR-3 animals per arm), so they are not confounded and stay in.

### Statistic

For one arm and one term set, the hit-series share is the fraction of the arm's distinct hit series in which at least one hit sample matches the term set.
Counting per series stops one large study from counting hundreds of times.
The pair statistic is the flight share minus the ground share.
A group's combined statistic is the mean over missions of the mean over that mission's pairs.

### Null

Flight and ground labels are permuted among animals and the arms are re-pooled and re-retrieved, 200 times.
Animals are recovered from sample names (`_M23` in RR-1, `_F1` and `_G1` with any `_techrep` suffix in RR-23 and similar); technical replicates stay with their animal, and a sample whose name gives no animal is its own animal.
Studies of one mission share animals, so a mission's studies are permuted jointly: one random flight set of the mission's original flight size is drawn over the union of its animals, and every study's arms are induced from it.
A draw that leaves any arm with fewer than two animals is redrawn.
When the number of distinct labelings is at most 200, all of them are used.
A study whose animal tokens conflict across arms falls back to a per-study permutation of samples.
**Correction made before any Test 3 retrieval ran.**
The rule above (one flight set over the mission's animals, redrawn when an arm falls below two animals) does not keep each study's arm sizes, which contradicts the arm-size guard below.
Planning the blocks showed it in practice: OSD-168 pools RR-1 and RR-3 animals, which joins 20 pairs into one block of 40 animals, and no random flight set in 400,000 draws matched every study's arm sizes.
The permutation actually used is a shared-priority permutation.
Pairs that share any animal form one block (a connected component, which is the precise form of "mission").
Each draw gives every animal in the block one random priority, and each study takes its own top-n animals as flight, where n is its observed flight count.
Each study's margin is then exactly a uniform random relabelling with its arm sizes kept, and an animal shared by several studies carries one priority into all of them.
A single-pair block with at most 200 labellings uses all of them.
The 78 pairs fall into 33 blocks, listed in `outputs/test3_blocks.csv`.
OSD-457's nine tissues have no animal identifiers in their sample names, so they are nine separate blocks; if they are the same animals, the combined null for groups containing more than one of them is too narrow, which matters for the bone group (mandible and temporal bone).

The per-pair p-value is (1 + permuted statistics at or above the observed one) / (1 + permutations).
The combined null draws one permutation per mission independently, 10,000 times.

### Guards

- **Specificity.** For each term set, 200 random words whose hit-series coverage is within 25% of the term set's are scored the same way; the term set's combined statistic is reported as a percentile among them.
- **Transcriptome concentration.** The raw L2 norm is a transcriptome-concentration axis (r = -0.990 with PC1, `REFERENCE.md` section 4), and a rejected "spaceflight-likeness" axis turned out to be exactly that.
  For each pair, the flight-minus-ground difference in mean raw member norm is correlated (Spearman) with the pair statistic for each term set.
- **Arm size.** Arm sizes are fixed by the permutation, which preserves them; the flight-minus-ground size difference is also correlated with the pair statistic.
- **Coverage.** The number of mouse muscle and bone series in ARCHS4 matching each term set is counted before testing, so that an empty term set is not mistaken for a negative result.

### Decision rule

The primary tests are the five (group, term set) combinations at k = 100 and k = 1,000: ten tests, whitened scoring, spaceflight-wording series excluded.
Step 1 **passes** if at least one primary test has a positive combined statistic with Holm-adjusted p < 0.05.
Plain cosine and the analysis that keeps spaceflight series are robustness checks and cannot rescue a failed primary test.
Step 2 runs only if step 1 passes: per tissue group, the GEO words most enriched in flight-only against ground-only hit series, with permutation p-values from the same 200 re-retrievals and per-series counts.
Every step-2 word is a hypothesis, never a finding.

## Results

### Test 2 results

Run on 2026-12-08 with label rules v2: 37,218 (family, query) pairs over 24,328 distinct ARCHS4 samples, 1,000 permutations per null.
The masked scan reproduced the app's `_topk_cosine_matrix` exactly (indices and scores) under both scorings before any neighbour was used.
No query fell short of 10 neighbours after removing its own series and 1,192 identical profiles (whitened).
Files: `outputs/test2_pooled.csv`, `outputs/test2_strata.csv`, `outputs/test2_summary.json`.

Pooled within-tissue result, whitened scoring (the verdict scoring).
Δ is P_DD minus P_HD; the 95% interval is the series bootstrap; p is 0.001 (the floor at 1,000 permutations) under both nulls for every row.

| Family | Δ, all strata | 95% interval | Null 2 mean | Excess over null 2 | Δ, solid organs | Disease / control queries (series) | Passes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| tumor | 0.593 | 0.555 to 0.630 | -0.032 | 0.625 | 0.595 | 3,123 (1,191) / 1,872 (742) | yes |
| neurodegeneration | 0.313 | 0.223 to 0.387 | -0.052 | 0.365 | 0.326 | 340 (124) / 1,201 (528) | yes |
| metabolic | 0.241 | 0.191 to 0.295 | -0.035 | 0.276 | 0.258 | 1,180 (441) / 1,535 (633) | yes |
| IBD | 0.283 | 0.207 to 0.362 | -0.018 | 0.300 | 0.303 | 341 (118) / 1,154 (499) | yes |
| fibrosis | 0.464 | 0.371 to 0.544 | -0.031 | 0.495 | 0.529 | 502 (151) / 1,196 (533) | yes |
| infection | 0.403 | 0.347 to 0.454 | -0.028 | 0.430 | 0.376 | 971 (437) / 1,500 (659) | yes |

Under plain cosine every Δ is smaller (tumor 0.524, neurodegeneration 0.226, metabolic 0.184, IBD 0.209, fibrosis 0.447, infection 0.336) and five of six families pass; IBD fails only on the series null's p (0.003 against the 0.001 threshold).
Whitened matching separates disease better than plain cosine in every family, which agrees with `docs/matching-benchmark.md`.

**Null 2 sits below zero, not at it.**
Permuting series fractions and redrawing labels pulls a query's own label away from its neighbours' on average, so the excess over null 2 is slightly larger than Δ itself.
Null 1 sits at -0.004 to -0.008.

**Tissue does not inflate this result.**
Counting neighbours from any organ bucket of the same species gives Δ within 0.03 of the within-tissue value for every family (tumor 0.569, neurodegeneration 0.323, metabolic 0.256, IBD 0.290, fibrosis 0.449, infection 0.387).
The reason is that a sample's top 10 is overwhelmingly in its own tissue already, so the tissue constraint removes few counted neighbours; the separation measured here is within tissue in either version.

**Coverage.**
A query counts only if at least one of its 10 neighbours is an eligible sample of its own tissue and species; 2,687 to 5,266 queries per family had none and are left out.
Counted neighbours average 3.2 to 4.6 per query.

**Per stratum, the strength is uneven, and the pooled pass leans on some tissues.**
Of the reportable strata (at least 20 disease and 20 control queries from at least 5 series each), every one has a positive Δ except one (fibrosis in human blood, -0.017), and the share individually significant at p ≤ 0.001 under both nulls is:
tumor 15 of 20, infection 6 of 11, fibrosis 4 of 7, IBD 1 of 3 (human intestine, Δ 0.345), metabolic 1 of 8 (mouse brain, Δ 0.673), neurodegeneration 1 of 3 (mouse brain, Δ 0.528).
Human brain neurodegeneration is positive but weak (Δ 0.170, series-null p 0.042), so the neurodegeneration pass rests on mouse models.
Metabolic disease is positive in all eight strata, but each is small enough that only mouse brain clears the per-stratum bar.

**Sibling series (diagnostic added after the results were read, not pre-registered).**
SuperSeries members and consecutive deposits from one lab usually carry adjacent GSE numbers, and excluding the query's own series does not remove them.
Dropping every neighbour whose GSE number is within 50 of the query's removes about 1% of neighbours and changes no family's excess over null 2 by more than 0.041 (neurodegeneration, 0.365 to 0.324) (`test2_siblings.py`, `outputs/test2_siblings.csv`, null 2 at 200 permutations).
That does not rule out related series filed far apart, or shared protocols across labs that study the same disease.

#### Test 2 verdict

All six families pass the pre-registered rule under whitened scoring, on all strata and on solid organs alone, so the general sentence is allowed:

> Within a tissue, Bridge RNA's nearest matches from other GEO studies share a sample's disease status far more often than chance: across six disease families (cancer, neurodegeneration, metabolic disease, IBD, fibrosis and infection), a disease sample's matches are 24 to 59 percentage points more often disease-labelled than a healthy sample's, against a null that keeps each study's labels together.

Three qualifiers belong with it wherever it is repeated.
The labels are keyword-derived with measured precision of 0.82 to 1.00 for disease and 0.74 to 0.86 for controls.
The evidence is strongest for cancer and weakest for neurodegeneration and metabolic disease, whose pass is carried by a few strata (mouse brain models in both).
"Matches from other studies" means other GEO series, which can still share a lab, a cohort or a protocol.
It is a statement about the embedding's neighbourhoods in this index, not a diagnostic: nothing here measures whether a single sample's disease status can be predicted.

### Test 3 results

Run on 2026-12-08: 78 pairs in 33 permutation blocks, 200 re-pooled and re-retrieved permutations per block (all labellings where there were fewer), 29,376 pooled queries, combined nulls from 10,000 Monte Carlo draws.
No arm was left with fewer than 1,000 hits after exclusions in any analysis.
The spaceflight-wording rule excluded 25 GEO series; the accession rule found 219 OSDR samples in 4 GEO series, all four already among those 25.
Files: `outputs/test3_combined.csv`, `outputs/test3_pairs.csv`, `outputs/test3_blocks.csv`, `outputs/test3_guards.csv`, `outputs/test3_specificity.csv`, `outputs/test3_overlap.csv`, `outputs/test3_summary.json`.

**Coverage, counted before testing.**
Of 864 mouse skeletal-muscle series in ARCHS4, 23 carry disuse wording, 7 atrophy wording and 71 aging wording.
Of 279 bone and cartilage series, **1** carries bone-loss wording, and of 1,943 bone marrow series, 5 do.
So the bone test was nearly empty before it ran: a null there says the index has almost no bone-loss studies to find, not that flight bone fails to find them.

#### Step 1, the ten primary tests

Whitened scoring, spaceflight-wording series excluded.
The statistic is the flight-minus-ground hit-series share, combined as the mean over blocks of the mean over pairs.

| Group | Term set | k | Pairs (blocks) | Statistic | Null mean | Null 95th percentile | p | Holm p | Pairs positive |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| muscle | disuse | 100 | 13 (5) | -0.0012 | -0.0001 | 0.0059 | 0.61 | 1 | 3 |
| muscle | disuse | 1,000 | 13 (5) | **+0.0135** | 0.0001 | 0.0055 | **0.0003** | **0.003** | 7 |
| muscle | atrophy | 100 | 13 (5) | +0.0047 | 0.0001 | 0.0050 | 0.064 | 0.58 | 1 |
| muscle | atrophy | 1,000 | 13 (5) | -0.0017 | 0.0000 | 0.0026 | 0.87 | 1 | 4 |
| muscle | aging | 100 | 13 (5) | +0.0085 | 0.0001 | 0.0132 | 0.13 | 1 | 5 |
| muscle | aging | 1,000 | 13 (5) | -0.0006 | -0.0003 | 0.0099 | 0.52 | 1 | 5 |
| bone | bone | 100 | 3 (3) | 0 | 0 | 0 | 1 | 1 | 0 |
| bone | bone | 1,000 | 3 (3) | 0 | -0.0001 | 0.0015 | 0.53 | 1 | 0 |
| all | radiation | 100 | 78 (33) | -0.0001 | 0.0000 | 0.0023 | 0.53 | 1 | 4 |
| all | radiation | 1,000 | 78 (33) | -0.0006 | 0.0000 | 0.0005 | 0.97 | 1 | 12 |

One of ten primary tests passes: muscle disuse at k = 1,000.
By the pre-registered rule, step 1 passes and step 2 runs.
The effect is small in absolute terms: about 1.4 percentage points more of a flight arm's distinct hit series contain a disuse-worded sample than of the ground arm's.

**What carries the one pass.**
Per pair (k = 1,000, whitened), the largest effect is OSD-714 soleus (+0.058, flight 8.2% of hit series against ground 2.4%, p 0.005), then OSD-666 quadriceps (+0.018, p 0.03), OSD-576 tibialis anterior (+0.014, p 0.06), OSD-104 soleus (+0.011, p 0.005), OSD-665 EDL (+0.011, p 0.12) and OSD-401 (+0.009, p 0.13); OSD-770 soleus is the most negative (-0.020), and four RR-1 pairs are negative.
Leaving one block out at a time (post hoc, added after step 1 was read; `test3_step2.py`, `outputs/test3_lobo.csv`):

| Block left out | Blocks | Statistic | p |
| --- | --- | --- | --- |
| none | 5 | 0.0135 | 0.0002 (0.0003 in the table above; the two are independent 10,000-draw Monte Carlo nulls) |
| RR-1 (OSD-99, 101, 103, 104, 105, 419) | 4 | 0.0182 | 0.0001 |
| OSD-326 | 4 | 0.0169 | 0.0001 |
| OSD-401 | 4 | 0.0146 | 0.0007 |
| RR-23 (OSD-576, 665, 666, 770) | 4 | 0.0155 | 0.0008 |
| **OSD-714 soleus** | 4 | **0.0024** | **0.18** |

**The pass rests on one study.**
Without OSD-714 the combined statistic falls from 0.0135 to 0.0024 and is no longer significant.
OSD-714's flight arm reaches eight disuse-worded series that its ground arm does not, and none the other way, and all eight are denervation or sciatic-nerve-transection studies, none of them hindlimb unloading (GSE201133, GSE217576, GSE232348, GSE233328, GSE137606, GSE111573, GSE136627, GSE220152; `test3_trace.py`, `outputs/test3_trace_osd714.csv`, post hoc); the matched hit samples are mostly not those studies' controls (82 samples without control wording against 3 control-like samples in the flight arm's disuse-matching hits).
Soleus is the muscle that atrophies most in unloading, so this is the biologically expected place for a signal to appear, but one study is one study.

**Robustness checks** (cannot rescue or sink the primary result, reported for completeness):

- **Plain cosine:** nothing passes; muscle disuse at k = 1,000 is -0.0016 (p 0.75), and the best primary-family p is 0.15 (muscle disuse at k = 100).
  The one signal exists only under the whitened scoring the app uses by default.
- **k = 100:** muscle disuse is -0.0012 (p 0.61); the effect appears only in the deeper top 1,000.
- **Spaceflight series kept:** muscle disuse at k = 1,000 is unchanged (+0.0135, p 0.0001); radiation stays null (p 0.53 and 0.98).
- **Pre-registered exclusion only (1e-6 rule, which excludes nothing):** muscle disuse is unchanged (p 0.0002), and radiation at k = 100 becomes positive (+0.0021, p 0.022; 0.0075 without the confounded pairs).
  With the accession-based correction that excludes OSDR's own GEO copies, the same analysis gives p 0.53, so the k = 100 radiation signal under the pre-registered rule is most plausibly flight arms matching their own or sibling OSDR deposits in GEO, which carry radiation wording; it is not counted as evidence.
- **Confounded pairs:** radiation without OSD-288 and OSD-289 is +0.0017 (p 0.14) at k = 100 and -0.0005 (p 0.96) at k = 1,000.

**Guards.**

- **Specificity.** Among 30 random words whose hit-series coverage is within 25% of the disuse set's, the disuse set's combined statistic at k = 1,000 ranks at the 100th percentile (none of the 30 is higher).
  Only 30 words met the coverage band, so this bounds the specificity coarsely: it says disuse is the top of a small comparison set, not that it is the top 1%.
- **Transcriptome concentration.** Across the 13 muscle pairs, the flight-minus-ground difference in mean raw member norm correlates with the disuse statistic at Spearman -0.39 (k = 1,000), so a flight arm's higher concentration does not explain a higher disuse share.
  For radiation over 78 pairs the correlations are 0.18 and -0.06.
- **Arm size.** The size difference correlates at 0.31 with the k = 1,000 disuse statistic and -0.77 with the k = 100 one, over 13 pairs; the permutation keeps arm sizes, so this is a description of the pairs, not a bias in the null.
- **The two arms mostly retrieve the same samples.** The median Jaccard overlap between a pair's flight and ground hits is 0.80 at k = 1,000 and 0.63 at k = 100 under whitening (0.74 and 0.50 under plain cosine).
  The flight-ground difference this test can see lives in the remaining fifth of each list.
  The exceptions are worth naming (whitened, k = 1,000, overlap below 0.35): OSD-612 cerebral hemisphere shares **no** hit at either depth, which points to a processing or batch split that lines up with the arms and that an animal permutation cannot tell from flight; the others are liver (OSD-164, 173, 463, 48) and thymus (OSD-244, 421, 515).
  No muscle pair is below 0.35, but **OSD-714 soleus is at 0.51**, well below the median, so the study that carries the one pass is also one whose arms retrieve unusually different lists; whether that is flight biology or a difference in how its two arms were processed cannot be told from here.

#### Step 2, flight-only against ground-only words (hypotheses)

For each group, every GEO word (the app's digest tokenizer over title, source name and characteristics) present in at least 5 flight-only or ground-only hit series was scored by the flight-only share minus the ground-only share, combined over pairs as in step 1, with a p-value from the same 200 re-retrievals per block (20,000 Monte Carlo draws) and Benjamini-Hochberg q within each group.
Whitened scoring, primary exclusions, k = 1,000.
File: `outputs/test3_step2_words.csv` (top 25 per group).

- **Muscle (98 words tested):** no word reaches q < 0.9.
  The top words by p are "none", "edl", "mdx", "mtm1", "fvb" and "denervation" (6 flight-only series, 0 ground-only, p 0.13); they are muscle-disease and genotype words with no multiple-testing support.
- **Bone (19 words tested):** "marrow" has the lowest p (25 flight-only series against 5, p 0.008, q 0.15); nothing reaches q < 0.05.
- **All pairs (778 words tested):** four words reach q < 0.05: "when" (q 0.019), "mtec" (12 flight-only series, 0 ground-only, q 0.019), "hsd" (q 0.039) and "sve" (q 0.049); "medullary" follows at 15 against 0 (q 0.36).
  Two of the four are not biology ("when" is a function word; "hsd" and "sve" are most likely strain or vendor tokens, such as Hsd for Envigo stocks).
  The one with a biological reading is **mTEC (medullary thymic epithelial cells)**: flight arms reach mTEC series that ground arms never do.
  Traced after the fact (`outputs/test3_trace_words.csv`), 9 of its 12 flight-only series come from one pair, OSD-515 thymus, 2 from OSD-421 thymus and 1 from OSD-457 thymus; none comes from the strain-confounded OSD-289.
  "medullary" is the same signal (13 of 15 from OSD-515).
  Both OSD-515 and OSD-421 are among the thymus pairs whose arms overlap least (0.35), so this hypothesis carries the same caveat as OSD-714: it may be arm-specific processing as much as thymic biology.
  "hsd", "sve" and "when" are each one series apiece from four or five unrelated pairs, which is what a vocabulary-wide test produces by chance in common tokens.

Every word above is a hypothesis for a follow-up study, not a finding of this one.

#### Test 3 verdict

Step 1 passed by its pre-registered rule, on a single test out of ten, and that pass does not survive leaving out one study.
The sentence the evidence allows is narrow:

> In one soleus spaceflight study, Bridge RNA's whitened matches for the flight animals reach Earth muscle-denervation studies that the ground animals' matches do not, consistent with known spaceflight muscle disuse; across 13 muscle pairs the effect is small (1.4 percentage points of hit series) and disappears without that study, and bone and radiation show nothing.

The general sentence, "spaceflight queries find the Earth biology spaceflight is known to cause", **cannot be said**, for four reasons:

- Only one of ten primary tests passed, it is carried by OSD-714, whose arms overlap unusually little, and it vanishes under plain cosine and at k = 100.
- Radiation, which reaches every tissue and has 78 pairs, is flat (p 0.53 and 0.97).
- Bone could not be tested: ARCHS4 holds one bone-loss-worded bone series, so the null is uninformative rather than negative.
- A flight arm and its ground arm share about 80% of their top 1,000 matches, so the index sees mostly tissue and study, and only a thin margin of flight-specific signal.

The term sets match how GEO studies describe themselves, not what their samples are; a disuse study's controls carry the same wording as its unloaded animals.
For OSD-714 the matched samples were mostly not labelled as controls, which is the stronger reading, but this was checked by hand for one study and not built into the statistic.
