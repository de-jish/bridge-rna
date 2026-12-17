# What the BRIDGE benchmarks could add to the app

Research only, 2026-12-08.
Nothing here is built.
Source: the ten packages under `benchmarks/` on the `sample_embeddings` branch of `alwalt/bridge-rna` (620 files in that branch's tree, read through the GitHub API).
The question Joshua asked: which of them add real value to Retrieve or Map without making the app more confusing.

## The short answer

One benchmark is a real candidate, and it is blocked on a file the repository does not contain.
One belongs in the documentation and the Matching explanation, not in the workflow.
The other eight have no honest surface in this app, and each is rejected below with its reason.

| Benchmark | Verdict | Where, if anywhere |
| --- | --- | --- |
| hallmark_retrieval | Conditional candidate, blocked on the head weights | A descriptive pathway readout in the inspector, never a ranking mode |
| cross_species_epilepsy | Supporting evidence only | The validity statement for the Hallmark readout on mouse samples |
| retrieval_geometry | Documentation | `docs/whitened-matching.md` and the Matching "i" text |
| drug_discovery | Reject | None |
| tissue_cancer_classification | Reject | None |
| representation_analysis | Reject | None |
| gene_function_prediction | Reject | None |
| cancer_survival | Reject | None |
| drug_response | Reject | None |
| imputation | Reject, but it prompts one measurement of our own | The upload path's gene-coverage check |

## Compatibility was checked, not assumed

The benchmarks were run on the same model and the same gene order the app uses, so their 512-d vectors are the app's 512-d vectors.

- The benchmark provenance records checkpoint sha256 `f3491bea...5325541`, and `checkpoints_performer/r7hnr92k/best_model.pt` here hashes to exactly that.
- It records `canonical_genes_sha256` `1dbe9a57...dbb8d`, which looks different from the app's `CANONICAL_GENES_SHA256` `3f887ac8...`.
  It is not a different vocabulary.
  `1dbe9a57...` is the sha256 of the file `data/archs4/train_orthologs/canonical_genes.csv` itself, and `3f887ac8...` is `canonical_gene_order_digest` over the same 15,165 symbols.
  Invariant 1 is satisfied.
- The Hallmark multispecies run used a 940,455-sample combined reference (510,709 human plus 429,746 mouse), which is the app's ARCHS4 index.

## hallmark_retrieval: the one candidate

### What it is

A frozen head maps a 512-d Bridge embedding to 50 numbers, one per MSigDB Hallmark pathway.
It was trained on human GTEx.
Its outputs are "continuous predictions of GTEx-standardized rank-mean Hallmark targets", and the package says plainly that they are not probabilities, GSEA scores or ssGSEA scores.
Because the head is a function of the embedding, applying it costs one small matrix product per vector, which the serving app could do in numpy without torch.

### Why it would add something the app does not have

Today the app can say what a match is (tissue, species, GEO title, Shared terms from the wording), but nothing about the biological state behind the expression.
A pathway readout is the first thing that would describe a sample from its expression rather than from its metadata.
For a spaceflight sample, "oxidative phosphorylation and DNA repair predicted high, inflammatory response predicted low" is a sentence a biologist can check against their own expectations.

### Why it is blocked

The head is not in the repository.
The `sample_embeddings` tree contains no weight file of any kind (`.pt`, `.pth`, `.npz`, `.npy`, `.safetensors`, `.onnx`).
The head exists there only as a hash, `frozen_hallmark_head_sha256` `f3f6c2dd...0538931`, plus the hash of its pathway order.
The research code that built it lives under a `research/` directory that is not on this branch either.

To build anything, the authors would need to provide three things, and nothing should be designed around a guess about any of them:

1. The weights, matching that hash.
2. The architecture: linear or MLP, and its activation if any.
3. The input contract: raw or L2-normalized 512-d, and any standardization applied before or after the head.

### What the evidence supports, and what it does not

**Do not offer it as a ranking mode, such as a third option under Matching.**
The numbers argue against it.

- For mouse queries against the human reference, tissue coherence in the top 5 falls to 0.053 under Hallmark-50 cosine, against 0.577 under Bridge-512.
  The head turns a cross-species search into noise.
- Organ-keyword agreement in the top 100 is 0.40 under Hallmark, against 0.46 under Bridge-512.
- Hallmark and Bridge top-100 neighbourhoods overlap by a median Jaccard of 0.11.
  The package calls them "related but materially distinct retrieval modes", which on a screen means a reader gets two different answers and has to choose between them.

Its one clear advantage is replicate consistency on OSDR: top-10 neighbour Jaccard between replicates is 0.61 to 0.63 under Hallmark-50 against 0.37 to 0.39 under Bridge-512.
That is a result-stability argument.
Result stability was removed from the app on 2026-09-05 at Joshua's request, so offering Hallmark retrieval on those grounds would reopen that decision.
It also has an obvious confound: a 50-d summary is coarser, so more stable neighbours may simply be more generic ones, which the lower organ-keyword agreement suggests.

**If it surfaces at all, it is a description.**
Two placements fit the app's existing rules.

- **The inspector, for the query and for the selected match.**
  The query's highest and lowest predicted pathways, and the same for the match beside it.
  It sits in the inspector because that is where a record's details already live, and it costs no space in the table.
- **A companion to Shared terms.**
  Shared terms describes a result set by its GEO wording.
  A pathway line would describe the same set by predicted state: the pathways on which the retrieved matches sit furthest from the reference.

Two caveats have to travel with either placement, and the readout is not worth shipping without them.

1. **"The matches preserve the query's pathway profile" is close to guaranteed, so it is not evidence.**
   The package reports a median Spearman of 0.96 between a query's predicted profile and its matches'.
   But the matches were ranked by closeness in the same 512-d space the head reads from, so near neighbours must have near predictions.
   Any claim of agreement needs a null first: random same-tissue sets from the reference, scored the same way.
   This is the methodological note in `CLAUDE.md` applied again: judge against a structure-free null of the same form.
2. **The head is human-trained and OSDR is mouse.**
   The best evidence for mouse is cross_species_epilepsy: on mouse kainate epilepsy, the head's predictions correlate with mouse GSEA at Pearson 0.38 to 0.58 across three phases, with 78% to 92% of pathways agreeing in sign.
   That is moderate transfer, not equivalence.
   The readout must say it is a prediction from a human-trained head, and for mouse samples it must say that transfer is partial.
   This is invariant 5 in another form: a readout must not present itself as equally valid where it is not.

### The tempting feature to test before building

A cohort comparison already runs two pooled queries, flight and ground.
Showing the difference in predicted pathways between the two arms, with each member's own values visible, looks like the spaceflight feature.
It is not the rejected difference-vector retrieval: it compares two sets of predictions and ranks nothing.
But nothing in the package shows it beats a null on OSDR.
The package found "robust flight enrichment" in only 24 of 88 eligible groups, and that was a property of retrieved hits, not of predicted pathways.
So it is an experiment to run first (arm differences against label-shuffled arms within each study), not a feature to promise.

## retrieval_geometry: documentation, not workflow

This is an independent replication of the app's own reason for whitened matching, on an overlapping but different setup.
It belongs in `docs/whitened-matching.md` as outside corroboration, and its one clearest figure belongs in the Matching "i" explanation.

- **Anisotropy explains why plain cosines all look high.**
  Over the 510,709 human ARCHS4 samples, the mean sample has cosine 0.937 to the mean direction, and the participation ratio is 2.9 out of 512 dimensions.
  That is why a plain cosine of 0.99 is not impressive here, which readers routinely misjudge.
- **Whitening helped exact-pair retrieval.**
  Recall@1 rose from 0.28 to 0.47 and recall@5 from 0.70 to 0.93.
- **Report the other direction too.**
  For GTEx-to-ARCHS4 tissue retrieval, annotated precision at k=5 fell from 0.963 to 0.940 under whitening, then rose at k=100 from 0.882 to 0.941.
  About 72% of hits had no usable tissue annotation, so those precisions rest on about a quarter of the hits.
- **The setups differ.**
  Their whitening was fitted on the 510,709 human samples only; the app's is fitted on all 940,455.
  The app's own benchmark (`docs/matching-benchmark.md`) remains the evidence for the app's default, and this package is context beside it, not a replacement.
- **It also supports showing rank beside score.**
  Among queries whose true pair ranked worse than 100, 72% still had cosine above 0.99 to it.
  The table already leads with rank; the "i" text can say why.

## Rejected, with the reason for each

**drug_discovery.**
Its OSDR validation studies (OSD-993, OSD-867, OSD-684) are none of the 70 studies in the app's corpus, and they are cultured cell and engineered-muscle models (irradiated cultures, bone-marrow stem cells, myobundles), where the app's corpus is mouse tissue.
Its gene modules come from integrated gradients, which needs the model and torch at serving time, against the app's offline/online split.
Its ChEMBL drug links are, in the package's own words, "experiment-generating pharmacological connections, not therapeutic efficacy", and a drug name beside a spaceflight sample on a NASA instrument would be read as more than that.
Its finding that Bridge-derived gene sets recur across studies more than differential-expression ones (recurrence 0.44 against 0.12) is interesting research, but it has no place in a retrieval workflow.

**tissue_cancer_classification.**
It shows tissue and cancer identity are linearly readable from the embedding, and states that it does not show superiority over PCA, and that GTEx and TCGA may have been in the pretraining corpus.
The app already colors by tissue from GEO metadata, which is a measurement rather than a prediction.
A predicted tissue beside a recorded one would add a second, weaker answer to a question already answered.

**representation_analysis and gene_function_prediction.**
Both study gene-level vectors (token embeddings at several layers, GO and OMIM probes).
The app has no gene view, and producing these vectors needs the model at serving time.

**cancer_survival and drug_response.**
Both are human oncology tasks (TCGA patient survival, cell-line IC50).
Neither touches spaceflight, mouse tissue, or retrieval.

**imputation.**
It reconstructs masked expression in TCGA, which needs inference and has no surface here.
It does prompt one question the app should answer with its own measurement.
The upload path rejects a file only when zero genes map through the ortholog table (`precompute/embed_upload.py`), so a file mapping a few hundred of 15,165 genes is embedded and trusted like a complete one.
The right check is not reconstruction accuracy but retrieval stability under gene dropout: drop genes from cached OSDR samples at increasing rates, re-embed, and measure top-k agreement with the full-gene result.
That would give the upload path a measured coverage floor below which it warns.
This is the app's own experiment, not something the benchmark answers.

## Decisions that are Joshua's

1. Whether to ask the BRIDGE authors for the Hallmark head's weights, architecture and input contract.
   Nothing on the candidate can start without them.
2. Whether model-predicted pathway values belong on the instrument at all.
   Every other number in the app is measured or computed from measurements, and this would be the first prediction.
3. Whether a stability-flavoured argument may return in any form, since the strongest Hallmark result is replicate consistency and result stability was removed on 2026-09-05.
4. Whether to run the upload gene-dropout measurement, which needs no outside input.
