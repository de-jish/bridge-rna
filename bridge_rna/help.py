"""The "i" explanations: what each feature does, and the code behind it.

Every entry is a short plain-language explanation plus, where it helps, a few
lines of the code that does the work, naming the file they come from. Joshua
asked for many of them so he can remove the ones he finds unnecessary: an
explanation is one `info(key)` call beside a label, and removing it is deleting
that call (the entry can stay or go).

**The code is quoted, never paraphrased, and a test keeps it honest.**
`tests/test_help.py` checks that every excerpt line other than `...` appears in
the file it cites, so an explanation can never show code the app no longer
runs. Excerpts are abridged with `...` and may drop indentation; they may not
rewrite a line.

The explanations are rendered once, hidden, by `library()` on the shell, and
`assets/info-popover.js` shows one in a body-level popover entirely in the
browser: opening an explanation never posts to the server.
Design: docs/help-and-guide.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from dash import html


@dataclass(frozen=True)
class Excerpt:
    """A few lines quoted from one file. `...` marks lines left out."""

    path: str
    lines: tuple[str, ...]


@dataclass(frozen=True)
class Entry:
    title: str
    body: tuple[str, ...]
    code: tuple[Excerpt, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        # A one-paragraph body written without its trailing comma is a str,
        # which would render one paragraph per character.
        if isinstance(self.body, str):
            object.__setattr__(self, "body", (self.body,))


def _x(path: str, *lines: str) -> Excerpt:
    return Excerpt(path, tuple(lines))


ENTRIES: dict[str, Entry] = {
    # --- Retrieve: the query --------------------------------------------------
    "query-source": Entry(
        "Query source",
        ("Three ways to ask \"which Earth samples look most like this?\": start "
         "from one spaceflight sample, from a group of animals searched "
         "together, or from your own counts file.",
         "All three are compared with the same 940,455 public Earth samples and "
         "give results in the same form."),
    ),
    "osdr-study": Entry(
        "Spaceflight study",
        ("A NASA spaceflight study from the Open Science Data Repository "
         "(OSDR), named OSD- and a number. Pick one, then a sample or a group "
         "from it; Sample and Cohort share this choice."),
    ),
    "osdr-sample": Entry(
        "Spaceflight sample",
        ("The sample to search with. All 2,108 searchable samples were "
         "prepared in advance, so a search takes about a second.",
         "Samples that cannot be searched stay in the list, greyed out, with "
         "the reason."),
    ),
    "number-of-matches": Entry(
        "Number of matches",
        ("How many of the most similar Earth samples to list, best first, from "
         "3 to 1,000. Rank 1 is the closest of all 940,455.",
         "Ranks never change when you filter, so a rank always means the same "
         "thing, and the same search always gives the same order."),
    ),
    "matching": Entry(
        "Matching",
        ("How similarity is measured. The model sums up each sample's gene "
         "activity as a list of numbers. Plain cosine compares those lists "
         "directly; Whitened first evens out the patterns nearly every sample "
         "shares, so the differences that tell tissues apart count for more.",
         "In a test searching with samples of known tissue, the closest matches "
         "were mostly the right tissue 69% of the time with Whitened, against "
         "64% with Plain cosine.",
         "The two give scores on different scales, so compare scores only "
         "within one setting."),
    ),
    "metadata-options": Entry(
        "Metadata options",
        ("Optional extra details fetched live from NCBI, such as study "
         "summaries and publications. Every match already shows its study, "
         "title, source and tissue without them."),
    ),
    # --- Retrieve: cohorts ----------------------------------------------------
    "group-by": Entry(
        "Group by",
        ("Which spaceflight samples are searched together as one group. A group "
         "is always one study and one organ; you choose whether to also split "
         "it by spaceflight arm (flight, ground, basal, vivarium).",
         "Organs are never mixed, because an average of liver and brain looks "
         "like no real sample. A few pairs measured to look alike, such as "
         "left and right retina, count as one organ."),
        (_x("bridge_rna/cohorts.py",
            "SAME_ORGAN: dict[str, str] = {",
            "\"left retina\": \"Retina\",",
            "\"right retina\": \"Retina\","),),
    ),
    "cohort": Entry(
        "Cohort",
        ("A group of animals searched as one. Each animal counts equally and "
         "the search uses their average.",
         "One animal's top matches vary a lot by chance, even between animals "
         "from the same cage; averaging the group gives much steadier results."),
        (_x("bridge_rna/cohorts.py",
            "# Every member scaled to length 1, so each animal gets one equal vote.",
            "members = _unit_rows(arr)",
            "pooled = members.mean(axis=0)"),),
    ),
    "cohort-members": Entry(
        "Members",
        ("The samples in this group. Untick one to leave it out of the next "
         "search.",
         "The number beside each says how closely that animal agrees with the "
         "rest of its group; the closer to 1, the more alike, so an unusual "
         "animal stands out."),
    ),
    "compare-against": Entry(
        "Compare against",
        ("Searches a second group that differs only in spaceflight arm, for "
         "example ground controls beside flight animals, then shows how many "
         "matches the two groups share.",
         "These are two separate searches; nothing is subtracted."),
        (_x("bridge_rna/callbacks.py",
            "shared = set(hits_df[\"gsm\"]) & set(other_hits[\"gsm\"])",
            "union = set(hits_df[\"gsm\"]) | set(other_hits[\"gsm\"])",
            "overlap = len(shared) / len(union) if union else 0.0"),),
    ),
    # --- Retrieve: upload -----------------------------------------------------
    "upload-counts": Entry(
        "Upload counts",
        ("Search with your own mouse RNA-seq sample. Upload a counts table with "
         "Ensembl gene IDs (ENSMUSG...) in the first column and one sample per "
         "column, then pick the column; it is compared with the same Earth "
         "samples.",
         "If its genes cannot be lined up exactly with the ones the model was "
         "trained on, the file is refused rather than giving a wrong answer."),
        (_x("precompute/embed_upload.py",
            "digest = sym[\"canonical_gene_order_digest\"](canonical_genes)",
            "expected = sym[\"CANONICAL_GENES_SHA256\"]",
            "if digest != expected:"),),
    ),
    # --- Retrieve: results ----------------------------------------------------
    "matches": Entry(
        "Matches",
        ("Earth samples from GEO, the public gene-expression archive, ranked by "
         "how similar the model finds their overall gene activity to your "
         "sample's. Similar activity is a lead, not proof of the same biology.",
         "Some samples were uploaded to GEO twice under different IDs; each copy "
         "keeps its row, marked \"Same data as\"."),
    ),
    "filter-series": Entry(
        "Series",
        ("Show only matches from the GEO studies you pick (a study is a "
         "\"series\", named GSE and a number). The number beside each is how "
         "many of your matches it holds."),
    ),
    "filter-tissue": Entry(
        "Tissue category",
        ("The tissue each sample came from, read from what its submitters wrote "
         "and sorted into broad categories. The same rules sort the spaceflight "
         "samples, so a liver is \"Liver\" on both sides.",
         "\"Other\" means a tissue was written but fits no category; "
         "\"Unknown\" means none was written."),
    ),
    "filter-species": Entry(
        "Species",
        ("Human or mouse. The Earth samples include both; the spaceflight "
         "samples are all mouse."),
    ),
    "filter-min-score": Entry(
        "Minimum score",
        ("Hide matches whose similarity score is below this number. Use the "
         "scores in the table as a guide: a cut-off chosen under Whitened does "
         "not carry over to Plain cosine."),
    ),
    "filter-text": Entry(
        "Text contains",
        ("Keep matches whose sample ID, study ID, title or source contains this "
         "text, in upper or lower case."),
    ),
    "shared-terms": Entry(
        "Shared terms",
        ("Words that appear unusually often in your matches' GEO titles and "
         "source names, hinting at what the matches have in common. Each word "
         "counts once per study, since one study often describes all its "
         "samples the same way.",
         "For example, \"muscle 8/22 18x\" means 8 of the 22 studies among your matches use "
         "\"muscle\", 18 times as many as 22 studies picked at random from the "
         "whole collection would. A word is listed only if at least 2 studies "
         "use it and it is at least 3 times as common as that.",
         "Press a word to show just the matches that use it."),
        (_x("bridge_rna/digest.py",
            "expected = matched_series * reference_with_word / reference_series",
            "ratio = matched_with_word / expected"),),
    ),
    "disease-labels": Entry(
        "Disease labels",
        ("How many matches come from samples whose GEO description names a "
         "disease (such as cancer) or a healthy control. This is what "
         "submitters wrote, not a diagnosis.",
         "\"Cancer 59/1000 6 studies expected 34.4\": 59 of your 1,000 matches "
         "are labelled cancer, from 6 studies, where random samples of the same "
         "tissues and species would give about 34. Well above expected means "
         "your matches lean toward that condition.",
         "In a hand check of 50 labels of each kind, 82 to 100% of disease "
         "labels and 74 to 86% of control labels were right. Press a label to "
         "list those matches; the Series column names their studies."),
        (_x("bridge_rna/conditions.py",
            "for label in range(1, len(LABEL_CODES)):",
            "expected[label] += table.rate(tissue, species, label)"),),
    ),
    "filter-retrieved-by": Entry(
        "Retrieved by",
        ("When comparing two groups: show matches found by either group, by "
         "both, or by only one."),
    ),
    "download-csv": Entry(
        "Download CSV",
        ("Saves exactly the rows on screen, in the same order, as a spreadsheet "
         "file. The search, filters and sort are written at the top, so you can "
         "tell later how the file was made."),
    ),
    "plot-switch": Entry(
        "Plots",
        ("One chart of the rows in the table. Score by rank shows how quickly "
         "similarity drops after the best match; Series shows how many matches "
         "each GEO study contributed; Network draws your sample, its matches "
         "and their studies, for up to 30 matches."),
    ),
    # --- Retrieve: the inspector ---------------------------------------------
    "query-details": Entry(
        "Query sample",
        ("The spaceflight sample you searched with: its study, tissue, whether "
         "it flew or stayed on the ground, and the other conditions NASA "
         "recorded. The study links to its NASA OSDR page.",),
    ),
    "match-details": Entry(
        "Match details",
        ("Everything known about the selected Earth sample: its study, title, "
         "source, tissue and species, plus the study summary and publication "
         "fetched from NCBI when you open it.",
         "The GSM (sample) and GSE (study) IDs open their GEO pages in a new "
         "tab."),
        (_x("bridge_rna/panels.py",
            "elif re.fullmatch(r\"G(?:SM|SE)\\d+\", accession):",
            "url = f\"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc={accession}\""),),
    ),
    "study-details": Entry(
        "GEO study",
        ("One GEO study and the matches it contributed. A study that "
         "contributes many matches is one whose samples, as a group, resemble "
         "yours."),
    ),
    "ai-summary": Entry(
        "AI summary",
        ("A language model reads your sample's details and the matches in view, "
         "with their study descriptions, and writes a short interpretation. "
         "Filtering the table changes what it reads.",
         "Check its claims against the records it cites: looking alike does "
         "not prove a shared cause."),
    ),
    # --- Map ------------------------------------------------------------------
    "projection": Entry(
        "Projection",
        ("Every sample drawn as one point, placed so that samples the model "
         "finds similar tend to sit close together. UMAP, t-SNE and PCA are "
         "three ways of flattening that onto a 2-D or 3-D map.",
         "Use the map for the big picture: distances on it are approximate and "
         "are not the scores used to rank matches."),
        (_x("precompute/build_projections.py",
            "reducer = umap.UMAP(",
            "n_components=n_components,",
            "n_neighbors=n_neighbors,",
            "min_dist=0.1,",
            "metric=\"cosine\","),),
    ),
    "dimensions": Entry(
        "Dimensions",
        ("Flat 2-D or rotatable 3-D. 3-D draws fewer background points so it "
         "stays smooth while you turn it."),
    ),
    "color-by": Entry(
        "Color by",
        ("Color every point by tissue or by species. The bar underneath shows "
         "how much of the map that choice can color; points it says nothing "
         "about are drawn faint rather than given a made-up category."),
    ),
    "layers": Entry(
        "Layers",
        ("Show or hide the 940,455 Earth samples from GEO (dots) and the 2,108 "
         "NASA spaceflight samples (diamonds)."),
    ),
    "point-budget": Entry(
        "Number of ARCHS4 points",
        ("How many Earth points to draw (ARCHS4 is the collection they come "
         "from). Fewer draw faster. The points drawn keep the same mix of "
         "human and mouse, and zooming in redraws that area in full."),
    ),
    "find-study": Entry(
        "Find a study",
        ("Type a GEO study ID (GSE and a number) or a NASA study ID (OSD- and a "
         "number) to mark its samples with an X; Fit study zooms to them.",
         "It finds IDs only. To see where a tissue sits, use Color by."),
    ),
    "your-retrieval": Entry(
        "Your retrieval",
        ("Your last search, drawn on the map: your sample (star) and its matches "
         "(small teal circles; squares for a second group). Fit results zooms "
         "to them and opens a list of exactly those matches."),
    ),
    "neighborhood": Entry(
        "Neighborhood explorer",
        ("The matches drawn on the map, the same rows as the results table. "
         "Pick one to see its details and where it sits. When comparing two "
         "groups, A and B switch between their matches."),
    ),
    "reset-view": Entry(
        "Reset view",
        ("Zoom back out to the whole map, undoing Fit study, Fit results or "
         "your own zooming."),
    ),
}


def info(key: str) -> html.Button:
    """The "i" button for `key`, to sit beside (never inside) a label.

    It carries only the key. The explanation itself is rendered once, in
    `library()` on the shell, and `assets/info-popover.js` copies it into one
    body-level popover when the button is pressed - so a key can appear any
    number of times without duplicate ids, and no panel is clipped by the
    scroll container its button happens to sit in.
    """
    entry = ENTRIES[key]
    return html.Button(
        "i", type="button", className="info-btn",
        **{"aria-label": f"About {entry.title}", "aria-haspopup": "dialog",
           "data-info": key},
    )


def _entry_children(key: str, entry: Entry) -> list:
    blocks: list = [html.H3(entry.title, className="info-title")]
    blocks += [html.P(p, className="info-text") for p in entry.body]
    for excerpt in entry.code:
        blocks.append(html.Figure(className="info-code", children=[
            html.Figcaption(excerpt.path, className="info-code-path"),
            html.Pre(html.Code("\n".join(excerpt.lines))),
        ]))
    return blocks


def library() -> html.Div:
    """Every explanation, hidden, once per page. Lives on the shell so it
    survives route changes; the popover script reads from it and never writes
    to it."""
    return html.Div(
        id="info-library", hidden=True,
        children=[html.Div(_entry_children(k, e), **{"data-info-entry": k})
                  for k, e in ENTRIES.items()],
    )
