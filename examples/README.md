# Example uploads: what a counts file has to look like

Three files here go into the Retrieve view's **Upload** tab.

| File | What it is |
| --- | --- |
| `osdr_upload_example.csv` | Real data: two columns lifted verbatim from OSD-100's unnormalized counts matrix (`GLDS-100_rna_seq_Unnormalized_Counts.csv`), one spaceflight eye and one ground control, all 55,536 gene rows. |
| `synthetic_upload_example.csv` | Made-up data, 70 KB: 2,000 genes by 3 invented eye samples. Safe to share and quick to try. |
| `upload_template.csv` | An empty template: the header and a few gene rows with blank counts, to show the shape. Fill it in before uploading; as it stands it is refused. |

Upload a file, pick a column, and press **Embed & search**.
The search runs as a job: the card shows each stage, and its link reopens the result for seven days, even after the page is closed.
The result is the same match table, inspector and plots that the sample picker produces.

### The synthetic example

`make_synthetic_example.py` writes it, seeded, so rerunning it rewrites the same file.
It takes the 2,000 most expressed genes of the OSD-100 eye example and, for three invented samples, draws each gene's count from a negative binomial around the mean of the two real columns; `synthetic_eye_C` has its top 100 genes damped so the three are not copies of one another.
None of it is a measurement.
It still lands where it should: on 2026-12-17 all five top matches for `synthetic_eye_A` were eye samples, at whitened scores 0.51 to 0.56.
Those scores are lower than a real eye sample gets, because more than 13,000 of the model's 15,165 genes read as 0.

### The template

```csv
gene_id,sample_1,sample_2
ENSMUSG00000000001,,
ENSMUSG00000000028,,
ENSMUSG00000000031,,
```

Replace the sample names with yours, add a row per gene, and put a raw count in every cell.
A whole transcriptome is best: genes you leave out are read as 0, and the fewer genes a column covers, the less its matches mean.

## The format, in one screenful

```csv
gene_id,Mmus_C57-6J_EYE_FLT_Rep1_M23,Mmus_C57-6J_EYE_GC_Rep1_M33
ENSMUSG00000000001,4064,3310
ENSMUSG00000000003,0,0
ENSMUSG00000000028,144,98
ENSMUSG00000000031,1603,1006
ENSMUSG00000000037,183,132
...
```

- **Column 1 is mouse Ensembl gene IDs.** `ENSMUSG...`. A version suffix is fine, `ENSMUSG00000000001.5` is stripped before the lookup.
- **Every other column is one sample.** The header cell is the sample's name, and it is what the column picker offers you. One column is fine; the picker only appears when there is a choice to make.
- **Cells are raw counts.** Unnormalized integers straight out of STAR/RSEM. Do not pre-normalize: the pipeline does TPM itself, and handing it TPM or CPM would normalize twice.
- **Row order does not matter** and neither does completeness. The file is reindexed onto the 15,165 canonical genes and anything missing is filled with 0.
- **The header cell of column 1 is ignored.** `gene_id` here, empty in the OSDR originals, both work.

## What is required and what is not

**Required:** the counts matrix. That is the entire input.

**Not required, and not currently accepted:** any metadata at all.
No tissue, no flight-vs-ground, no strain, sex, duration, or OSD accession.
The 512-d query vector is a pure function of one counts column, so no metadata you could supply would move a single retrieved hit or change a single similarity score.
Metadata would only fill in the inspector's Biology rows and give the summary model something to reason about, both of which are blank for an uploaded sample today.

## The rules that will reject a file

Each of these fails with one clean line in the status banner rather than producing a wrong answer quietly.

| Input | What happens |
| --- | --- |
| Mouse Ensembl IDs (`ENSMUSG...`) | Accepted. This is the contract. |
| Human Ensembl IDs (`ENSG...`) | **Rejected.** Zero genes map through the mouse-to-human ortholog table. OSDR spaceflight data is *Mus musculus* and the preprocessing maps into human ortholog space, so a human matrix is not silently mis-mapped. |
| Gene symbols (`Actb`, `Gapdh`) | **Rejected**, same reason: the ortholog table is keyed on Ensembl IDs. |
| A column with no counts (every cell empty or 0, as in the template) | **Rejected** as the file is loaded: "Column 'sample_1' has no counts". Until 2026-12-17 it was embedded and came back with five meaningless matches. |
| Negative or infinite values | **Rejected**: raw counts are never below 0. |
| Counts only on genes the model does not read | **Rejected** before the model loads, rather than dividing by 0 in TPM. |
| No sample columns (one column total) | **Rejected.** "Expected mouse Ensembl gene IDs in the first column and one or more sample columns." |
| Not a parseable table | **Rejected** with the parser's reason. |
| Over 200 MB | **Rejected** before anything is read. The cap is `MAX_UPLOAD_BYTES`. |
| A gene order that is not the canonical one | **Aborted before any vector exists.** This is invariant 1, the gene-digest gate, and it is the one failure that would otherwise be invisible. |

## Accepted variations

- `.csv` (comma) and `.tsv` / `.txt` (tab).
- Gzipped: `.csv.gz`, `.tsv.gz`. Pandas decompresses by suffix.
- Version-suffixed IDs, as above.
- Duplicate gene IDs, which are summed after the ortholog mapping rather than being an error.
- Extra sample columns you do not intend to query. Only the column you pick is embedded.

## Why you can trust an uploaded score against a catalog one

`precompute/embed_upload.py` does not re-implement preprocessing.
It imports the exact symbols the corpus build uses through `manifold/bridge_rna.py`, runs the same ortholog map, the same canonical reindex, the same TPM and `log1p`, and the same `model.encode(x, None, normalize=False)`.
`tests/test_upload_ingestion.py::test_live_upload_embedding_matches_the_cached_corpus_vector` uploads a catalog sample's own counts and checks the live vector reproduces its precomputed one, measured at cosine 1.0 and max absolute difference 0.0.
That is what makes a cosine of 0.83 against a GEO sample mean the same thing whichever path produced it.

Design notes: [`docs/design-notes.md`](docs/design-notes.md#file-ingestion).
Browser-level verification of this file: `tests/e2e_upload_check.py`.
