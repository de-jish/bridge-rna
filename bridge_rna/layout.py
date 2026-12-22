"""The retrieval view: search controls, the network canvas, and the inspector.

This used to be a module-level `app.layout = ...`. It is a function now because
the view is mounted by the router in `app.py` rather than being the whole page,
and because the shared header moved up into the shell - the retrieval view no
longer draws its own.

Counts in the header are computed once at import, not per request; they read a
manifest and a TSV that do not change while the app is running.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import parse_qs

from dash import dcc, html

from . import cohorts as C
from . import help as info_help
from .config import DEFAULT_ENTREZ_EMAIL, OSDR_METADATA_PATH
from .osdr import _eligible_osdr_count, load_osdr_samples
from .panels import build_gene_list_banner, build_setup_banner
from .results_view import (build_matching_control, build_plot_panel, build_results_panel,
                           build_topk_control)
from .retrieval import _archs4_sample_count
from .util import _safe_str


def _label_row(label: Any, info: str | None) -> Any:
    """A label with its "i" beside it. The button sits next to the label, never
    inside it, so clicking the label text does not open the explanation and the
    button's name is not folded into the control's."""
    if info is None:
        return label
    return html.Div(className="control-label-row",
                    children=[label, info_help.info(info)])


def _labelled(label_id: str, label: Any, *children: Any,
              info: str | None = None) -> Any:
    """A control and the label that names it, tied together for a screen reader.

    Dash 4 renders a Dropdown as a button named by its own *value*
    (`aria-labelledby` pointing at the value span) and a Slider as a Radix
    thumb with no name at all, so "OSDR study: OSD-100" was announced as
    "OSD-100, button" and the top-k slider as "5, slider". A visible `<label>`
    next to them changes nothing, because neither renders a labelable element
    to point `for` at.

    Wrapping the pair in a named group is what does work: the group's name is
    announced on entry and the control's value follows it. It costs one id and
    two attributes per control, and nothing visual.
    """
    return html.Div(
        className="control",
        role="group",
        **{"aria-labelledby": label_id},
        children=[
            _label_row(html.Label(label, id=label_id, className="control-label"), info),
            *children,
        ],
    )


samples_df = load_osdr_samples(OSDR_METADATA_PATH)
study_options = sorted(samples_df["study_id"].dropna().astype(str).unique().tolist())
default_study = study_options[0] if study_options else ""
default_samples = samples_df[samples_df["study_id"] == default_study]
default_sample_id = default_samples.iloc[0]["sample_id"] if not default_samples.empty else ""

ARCHS4_SAMPLE_COUNT = _archs4_sample_count()
ELIGIBLE_OSDR_COUNT = _eligible_osdr_count(samples_df)


_STUDY_ID = re.compile(r"(?:OSDR?-?)?0*(\d{1,6})", re.I)


def linked_study(search: str | None) -> tuple[str, str]:
    """The study a link asks for, as `(study, problem)`; both "" for no request.

    Two links name a study. `/?q=<sample_id>` is how the map hands over one
    sample. `/?study=OSD-104` is the public one, for other sites to link to, so
    it forgives case and a missing prefix, and says so when it cannot be
    followed: opening on some other study without a word would show the reader
    data they did not ask for. A GLDS number is refused rather than read as an
    OSD one, because the two differ for 20 of the 94 studies here
    (OSD-714 is GLDS-638).
    """
    params = parse_qs((search or "").lstrip("?"))
    sample_id = _safe_str(params.get("q", [""])[0])
    if sample_id:
        match = samples_df.loc[samples_df["sample_id"].astype(str) == sample_id]
        if not match.empty:
            return _safe_str(match.iloc[0]["study_id"]), ""
    asked = _safe_str(params.get("study", [""])[0]).strip()
    if not asked:
        return "", ""
    named = _STUDY_ID.fullmatch(asked)
    if named is None:
        return "", (f"The link asked for \"{asked[:40]}\", which is not an OSDR study "
                    f"number like OSD-104. Showing {default_study} instead.")
    study = f"OSD-{named.group(1)}"
    if study in study_options:
        return study, ""
    return "", (f"{study} is not one of the {len(study_options)} mouse RNA-seq studies "
                f"in this tool. Showing {default_study} instead.")


def study_request(search: str | None) -> str:
    """The part of a query string that names a study, to tell a new request
    from an unrelated change: an upload job writes `?job=` beside it."""
    params = parse_qs((search or "").lstrip("?"))
    return "|".join(_safe_str(params.get(key, [""])[0]).strip() for key in ("q", "study"))


def _initial_study(search: str | None = None) -> str:
    """The study to open on, honouring a link when its query string is known.

    The router knows it when it mounts this view, so leaving for the map and
    coming Back keeps the linked study. A page load does not: Dash fetches the
    layout from `/_dash-layout`, whose request carries no query string
    (measured 2026-12-08), so a link opens on the default study and
    `callbacks.study_from_query_string` moves it once `dcc.Location` publishes
    `search` on mount.
    """
    return linked_study(search)[0] or default_study


# --- The query source switch -------------------------------------------------
#
# One list drives the tablist, the panels, the action buttons and the callback
# that swaps between them, so a fourth query source is one entry here rather
# than four edits that can disagree. Same reason `app.ROUTES` exists.
#
# Each mode carried a one-line `hint` under the switch until 2026-08-11 - "One
# OSDR sample against every ARCHS4 sample", and two like it. They are gone. Each
# restated its own tab in a longer form, and the panel underneath answers the
# same question concretely a moment later: Sample shows a study and a sample
# picker, Cohort shows the facet chips, Upload shows a dropzone that names the
# file format it wants. The line was a caption on a control the reader was
# already looking at, and it pushed the picker three lines further down the
# rail on the mode a first-time reader lands in.
QUERY_MODES = (
    {"key": "sample", "label": "Sample",
     "button_id": "search-button", "button_label": "Search"},
    {"key": "cohort", "label": "Cohort",
     "button_id": "cohort-search-button", "button_label": "Search cohort"},
    {"key": "upload", "label": "Upload",
     "button_id": "upload-search-button", "button_label": "Embed & search"},
)
DEFAULT_QUERY_MODE = QUERY_MODES[0]["key"]


def build_mode_switch(active: str = DEFAULT_QUERY_MODE) -> Any:
    """The Sample / Cohort / Upload segmented control.

    A tablist rather than three stacked control groups. The rail used to show
    the sample picker and the upload dropzone at the same time, which asked the
    reader to work out which one was armed; only one query source can run, so
    only one is shown. The rail is shorter for it, not longer.

    Built from real buttons with `role="tab"` rather than from a styled
    `dcc.RadioItems` for two reasons: the semantics are exactly a tab set, since
    each one swaps a panel, and it keeps the markup ours rather than depending
    on Dash's internal class names, which changed under us once already between
    major versions.
    """
    tabs = html.Div(
        className="mode-switch",
        role="tablist",
        **{"aria-label": "Query source"},
        children=[
            html.Button(
                m["label"],
                id=f"mode-tab-{m['key']}",
                className="mode-tab" + (" is-active" if m["key"] == active else ""),
                n_clicks=0,
                role="tab",
                **{"aria-selected": "true" if m["key"] == active else "false",
                   "aria-controls": f"mode-panel-{m['key']}"},
            )
            for m in QUERY_MODES
        ],
    )
    # Beside the tablist rather than in it: a tablist may only own tabs.
    return html.Div(className="mode-switch-row",
                    children=[tabs, info_help.info("query-source")])


def build_cohort_facet_chips() -> Any:
    """The Group by row: which columns define a cohort.

    Only the facets a user can choose get a chip. Organ is in every definition
    and draws none, because a chip that can never change says nothing the
    cohort's own label does not.

    Every chip is a button rather than a checkbox because the pinned one has to
    be legible as "this is part of the definition and cannot be removed" rather
    than as "disabled control", and a disabled checkbox reads as the latter.
    """
    return html.Div(
        className="facet-chips",
        role="group",
        **{"aria-label": "Facets that define a cohort"},
        children=[
            html.Button(
                f.label,
                id={"type": "facet-chip", "key": f.key},
                className=("facet-chip"
                           + (" is-on" if f.default else "")
                           + (" is-pinned" if f.pinned else "")),
                n_clicks=0,
                disabled=f.pinned,
                title=(f.reason if f.pinned else
                       f"Group cohorts by {f.label.lower()}"),
                **{"aria-pressed": "true" if f.default else "false"},
            )
            for f in C.CHIP_FACETS
        ],
    )


def build_cohort_panel() -> Any:
    """Define and inspect the member selection for pooled cohort retrieval."""
    return html.Div(
        id="mode-panel-cohort",
        className="mode-panel",
        role="tabpanel",
        style={"display": "none"},
        children=[
            _labelled(
                "cohort-facets-label",
                "Group by",
                build_cohort_facet_chips(),
                # The rail's rule: the fact that qualifies a control sits
                # directly under that control. This says what the current
                # definition produced, so it belongs here and not in a
                # summary elsewhere.
                html.Div(id="cohort-facet-summary", className="facet-summary"),
                info="group-by",
            ),
            _labelled(
                "cohort-dropdown-label", "Cohort",
                dcc.Dropdown(id="cohort-dropdown", clearable=False,
                             placeholder="Select a cohort"),
                info="cohort",
            ),
            html.Div(id="cohort-card", className="cohort-card-slot"),
            html.Details(
                className="cohort-members",
                children=[
                    html.Summary(id="cohort-members-summary",
                                 className="cohort-members-summary",
                                 children="Members"),
                    html.Div(
                        className="cohort-members-body",
                        children=[
                            html.Div(className="control-label-row", children=[
                                html.Div(
                                    "Clear a sample to exclude it from the pooled query.",
                                    className="control-hint"),
                                info_help.info("cohort-members"),
                            ]),
                            dcc.Checklist(id="cohort-members",
                                          className="member-list",
                                          options=[], value=[]),
                        ],
                    ),
                ],
            ),
            _labelled(
                "cohort-compare-label",
                ["Compare against ",
                 html.Span("optional", className="control-hint")],
                dcc.Dropdown(id="cohort-compare-dropdown", clearable=True,
                             placeholder="No comparison"),
                html.Div(id="cohort-compare-hint", className="control-hint"),
                info="compare-against",
            ),
            # The second pooled query gets its own card, under its own picker,
            # for the same reason the first one sits under the cohort dropdown:
            # the fact that qualifies a control belongs against that control. A
            # comparison runs two independent pooled queries and the interface
            # used to state the size and stability of only one of them, while
            # giving the other a color in the network figure and on the map.
            html.Div(id="cohort-compare-card", className="cohort-card-slot"),
            dcc.Store(id="cohort-facets-store",
                      data=list(C.DEFAULT_FACETS)),
        ],
    )



def build_graph_legend(kind: str = "sample") -> Any:
    """Horizontal legend strip explaining node shapes/colors + edge encoding.

    The comparison figure draws no GSE nodes and two query stars whose colors
    carry meaning, so it gets a different strip: the color key lives in the
    figure's own legend, and this one is left to say what the marks are.
    """
    query_label = {"sample": "Query sample",
                   "cohort": "Pooled cohort query",
                   "comparison": "Pooled cohort queries (2)"}[kind]
    items: list[Any] = [
        html.Div(className="legend-item", children=[
            html.Span(className="legend-swatch " + (
                "legend-swatch--star" if kind == "comparison" else "legend-swatch--query")),
            html.Span(query_label),
        ]),
        html.Div(className="legend-item", children=[
            html.Span(className="legend-swatch legend-swatch--circle" + (
                " legend-swatch--comparison-hit" if kind == "comparison" else "")),
            html.Span("GSM sample (ARCHS4 hit)"),
        ]),
    ]
    if kind != "comparison":
        items.append(html.Div(className="legend-item", children=[
            html.Span(className="legend-swatch legend-swatch--diamond"),
            html.Span("GSE study"),
        ]))
    if kind == "comparison":
        items.append(html.Span(className="legend-divider"))
        items.append(html.Div(className="legend-note", children=[
            html.Span("Edge color identifies the retrieving cohort."),
        ]))
    return items


def build_view(search: str | None = None) -> html.Div:
    """The retrieval view, everything below the shared header.

    `search` is the page's query string, passed by the router when it mounts
    this view so the picker starts on the study the address names. See
    `_initial_study` for why a page load cannot do the same.
    """
    initial_study = _initial_study(search)
    link_note = linked_study(search)[1]
    return html.Div(
        className="app-root",
        children=[
            build_setup_banner(),
            build_gene_list_banner(),
            html.Div(
                className="app-grid",
                children=[
                    # ---- Left: tool panel ----
                    html.Aside(
                        className="sidebar",
                        children=[
                            html.H2("Search controls", className="visually-hidden"),
                            html.Div(
                                className="control-group control-group--query",
                                children=[
                                    build_mode_switch(),
                                    # Shared by Sample and Cohort, because both
                                    # ask the catalog and a reader who has picked
                                    # a study should not have to pick it twice
                                    # to look at the same study two ways.
                                    html.Div(
                                        id="study-group",
                                        className="control",
                                        role="group",
                                        **{"aria-labelledby": "study-dropdown-label"},
                                        children=[
                                            _label_row(
                                                html.Label("Spaceflight study (OSDR)", id="study-dropdown-label",
                                                           className="control-label"),
                                                "osdr-study"),
                                            dcc.Dropdown(
                                                id="study-dropdown",
                                                options=[{"label": s, "value": s} for s in study_options],
                                                value=initial_study,
                                                clearable=False,
                                            ),
                                            html.Div(link_note, id="study-link-note", role="status",
                                                     className="study-link-note"),
                                            # The link last answered. It lives in the
                                            # view, so a remount starts from the
                                            # address the view was just built for.
                                            dcc.Store(id="study-link-store", data={
                                                "request": study_request(search),
                                                "study": initial_study,
                                                "note": link_note,
                                                "shown": initial_study}),
                                        ],
                                    ),
                                    html.Div(
                                        id="mode-panel-sample",
                                        className="mode-panel",
                                        role="tabpanel",
                                        children=[
                                            _labelled(
                                                "sample-dropdown-label", "Spaceflight sample (OSDR)",
                                                dcc.Dropdown(id="sample-dropdown", clearable=False),
                                                info="osdr-sample",
                                            ),
                                            html.Div(id="sample-preview", className="sample-preview"),
                                        ],
                                    ),
                                    build_cohort_panel(),
                                    html.Div(
                                        id="mode-panel-upload",
                                        className="mode-panel",
                                        role="tabpanel",
                                        style={"display": "none"},
                                        children=[
                                            _label_row(
                                                html.Div("Counts file", className="control-label"),
                                                "upload-counts"),
                                            dcc.Upload(
                                                id="upload-counts",
                                                className="upload-dropzone",
                                                multiple=False,
                                                children=html.Div([
                                                    html.Div("Drop a counts file or click to browse",
                                                             className="upload-dropzone-title"),
                                                    html.Div(
                                                        "CSV/TSV, mouse Ensembl gene IDs in column 1, "
                                                        "samples in columns.",
                                                        className="upload-dropzone-hint"),
                                                ]),
                                            ),
                                            html.Div(id="upload-preview", className="sample-preview"),
                                            html.Div(
                                                id="upload-column-control",
                                                className="control",
                                                style={"display": "none"},
                                                role="group",
                                                **{"aria-labelledby": "upload-column-label"},
                                                children=[
                                                    html.Label("Sample column", id="upload-column-label",
                                                               className="control-label"),
                                                    dcc.Dropdown(id="upload-sample-column", clearable=False),
                                                ],
                                            ),
                                            dcc.Store(id="upload-store"),
                                            html.Div(id="job-history-panel"),
                                        ],
                                    ),
                                    dcc.Store(id="query-mode-store", data=DEFAULT_QUERY_MODE),
                                    # Written once by the guided example
                                    # (`assets/example.js`), only so its
                                    # clientside callback has an output.
                                    dcc.Store(id="example-store"),
                                ],
                            ),
                            html.Div(
                                className="control-group",
                                children=[
                                    build_topk_control(),
                                    build_matching_control(),
                                ],
                            ),
                            html.Details(
                                className="control-group advanced-group",
                                children=[
                                    html.Summary(
                                        className="advanced-summary",
                                        children=[
                                            html.Span("Metadata options", className="control-group-title"),
                                        ],
                                    ),
                                    html.Div(
                                        className="advanced-body",
                                        children=[
                                            html.Div(
                                                className="control",
                                                children=[
                                                    # `htmlFor` rather than the
                                                    # group wrapper the
                                                    # dropdowns need: dcc.Input
                                                    # puts the id on the input
                                                    # itself, so a real label
                                                    # association is available
                                                    # here and is stronger.
                                                    _label_row(html.Label(
                                                        "Email for NCBI lookups",
                                                        htmlFor="entrez-email-input",
                                                        className="control-label",
                                                    ), "metadata-options"),
                                                    dcc.Input(
                                                        id="entrez-email-input",
                                                        type="email",
                                                        value=DEFAULT_ENTREZ_EMAIL,
                                                        placeholder="name@domain.com",
                                                        className="dash-input",
                                                    ),
                                                ],
                                            ),
                                            # Off by default now. Every hit
                                            # already arrives with its GEO
                                            # series, title, source name and
                                            # tissue from the local cache; this
                                            # adds study abstracts, overall
                                            # design, and PubMed records, at a
                                            # network round trip per accession.
                                            # Leaving it on made a 0.8 s search
                                            # take 11 s, for text most searches
                                            # never open. The inspector fetches
                                            # it for the one hit you click, and
                                            # the AI panel fetches it for all of
                                            # them before it writes.
                                            #
                                            # That cost used to be spelled out in
                                            # a hint under the tick. It is gone:
                                            # the toggle sits inside a disclosure
                                            # for metadata options, the
                                            # default is off, and the sentence
                                            # was three lines of rail explaining
                                            # a control most searches never open.
                                            dcc.Checklist(
                                                id="biopython-toggle",
                                                options=[{
                                                    "label": " Fetch study abstracts and publications during search",
                                                    "value": "on",
                                                }],
                                                value=[],
                                                className="dash-checklist",
                                            ),
                                        ],
                                    ),
                                ],
                            ),
                            html.Div(
                                className="control-group",
                                children=[
                                    # One action slot, three buttons, exactly one
                                    # of them visible. Keeping three ids rather
                                    # than relabelling one keeps each mode's
                                    # callback, disabled rule and running
                                    # indicator its own, and keeps the action in
                                    # one place on the rail no matter the mode.
                                    html.Div(
                                        id="action-slot-sample",
                                        children=[
                                            html.Button("Search", id="search-button",
                                                        n_clicks=0, className="btn-primary"),
                                            html.Div(id="query-running-indicator",
                                                     className="running-indicator"),
                                        ],
                                    ),
                                    html.Div(
                                        id="action-slot-cohort",
                                        style={"display": "none"},
                                        children=[
                                            html.Button("Search cohort", id="cohort-search-button",
                                                        n_clicks=0, className="btn-primary",
                                                        disabled=True),
                                            html.Div(id="cohort-running-indicator",
                                                     className="running-indicator"),
                                        ],
                                    ),
                                    html.Div(
                                        id="action-slot-upload",
                                        style={"display": "none"},
                                        children=[
                                            html.Button("Embed & search",
                                                        id="upload-search-button",
                                                        className="btn-primary",
                                                        n_clicks=0, disabled=True),
                                            html.Div(id="upload-running-indicator",
                                                     className="running-indicator"),
                                        ],
                                    ),
                                    # The upload job this tab follows, on every
                                    # mode tab, because a job opened from its
                                    # link may land on any of them.
                                    html.Div(id="upload-job-panel"),
                                    html.Div(id="upload-job-announce", role="status",
                                             className="visually-hidden"),
                                    html.Div(
                                        id="search-status",
                                        children=None,
                                    ),
                                    # The second act, offered only once there is
                                    # something to see there. Hidden until a
                                    # search succeeds; a link to "see your
                                    # results on the map" before any results
                                    # exist would be an empty promise.
                                    dcc.Link(
                                        id="see-on-map",
                                        href="/map",
                                        className="btn-ghost",
                                        style={"display": "none"},
                                        children="View matches on map",
                                    ),
                                ],
                            ),
                            # hits-store lives on the shell (app.py): it
                            # has to outlive this view so the map can draw
                            # the retrieval. selected-node-store is genuinely
                            # local - which node of *this* network is open.
                            dcc.Store(id="selected-node-store"),
                        ],
                    ),
                    # ---- Center: the matches, then one plot of them ----
                    html.Main(
                        className="workspace results-workspace",
                        children=[
                            build_results_panel(),
                            build_plot_panel(build_graph_legend("sample")),
                        ],
                    ),
                    # ---- Right: inspector ----
                    html.Aside(
                        className="inspector",
                        children=[
                            html.Div(id="details-panel", className="panel details-panel"),
                            html.Details(
                                className="panel ai-panel advanced-group",
                                children=[
                                    html.Summary(
                                        "AI summary", className="advanced-summary",
                                    ),
                                    html.Div(className="control-label-row", children=[
                                        html.Span("About this summary", className="control-hint"),
                                        info_help.info("ai-summary"),
                                    ]),
                                    html.P(
                                        "Generated interpretation of the primary query and its matches. "
                                        "Check claims against the source records; similarity does not establish a shared mechanism.",
                                        className="details-empty-hint",
                                    ),
                                    html.Button(
                                        "Generate AI summary",
                                        id="ai-summary-button",
                                        n_clicks=0,
                                        className="btn-secondary",
                                    ),
                                    html.Div(id="ai-summary-status", className="ai-status"),
                                    dcc.Markdown(id="ai-summary-output", className="ai-output"),
                                ],
                            ),
                        ],
                    ),
                ],
            ),
        ],
    )
