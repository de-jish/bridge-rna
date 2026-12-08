"""The welcome card: what Bridge RNA is, four ways in, and the words it uses.

A first-time reader used to land on a form (study, sample, matches, matching)
with a 20-slide tour opening over it. The tour explains every control, which
is the wrong first question: a new reader first needs to know what the tool
is for and what to do first. This card answers that in one screen and hands
off to the tour for anyone who wants the whole walkthrough.

It is a closed native `<dialog>` on the shell, beside the tour, for the same
reason the tour lives there: a route change replaces the header and the view,
and must not destroy an open dialog. No callback touches it;
`assets/welcome.js` opens it once on a first visit (the rule the tour used to
follow), from the header's "Getting started", and runs the guided example.

Design: docs/onboarding-clarity.md.
"""
from __future__ import annotations

from typing import Any
from urllib.parse import quote

from dash import html

# The guided example. A mouse soleus from the Rodent Research flight arm of
# OSD-714: the cached path answers it in about half a second, every one of its
# top 30 matches is skeletal muscle, and its closest Earth series is a
# hindlimb-unloading study - an Earth model of the disuse spaceflight causes.
# That makes the result legible to someone who has never seen the tool.
EXAMPLE_SAMPLE = "OSD-714|DRS284033"
EXAMPLE_LABEL = "Mouse soleus muscle after spaceflight"
EXAMPLE_STUDY = "OSD-714"
# Enough rows for the shared terms and the disease labels to describe, and
# still one page of the table.
EXAMPLE_MATCHES = 30


def example_href() -> str:
    """The full-page link that opens the example and runs its search.

    A plain link, not `dcc.Link`: a client-side change of `url.search` only
    moves the study dropdown when the study differs, so from a page already on
    OSD-714 the sample would never be set. A page load goes through
    `layout._initial_study` and `update_sample_options`, which both honour
    `?q=` on a cold start; `results_view.requested_k` honours `?k=`.
    """
    return f"/?q={quote(EXAMPLE_SAMPLE, safe='')}&k={EXAMPLE_MATCHES}&example=1"


# One line each, in the order a new reader meets them on screen.
GLOSSARY: tuple[tuple[str, str], ...] = (
    ("OSDR",
     "NASA's Open Science Data Repository. The spaceflight samples you start "
     "from: 2,108 mouse RNA-seq samples from space missions and their ground "
     "controls."),
    ("ARCHS4 and GEO",
     "940,455 public human and mouse RNA-seq samples from the Gene Expression "
     "Omnibus (GEO), processed by ARCHS4. These are the Earth samples searched."),
    ("Match",
     "An Earth sample whose overall pattern of gene activity is close to your "
     "sample's. A match is a resemblance, not a diagnosis."),
    ("Score",
     "How close a match is; higher is closer. Near the top, scores often differ "
     "only in the third decimal, so read the tissue, study and wording of the "
     "matches rather than the number alone."),
    ("Rank",
     "A match's position among all 940,455 Earth samples. Filtering the table "
     "never renumbers it."),
    ("GSE and GSM",
     "A GEO study (series) and one sample in it. Most studies deposit many "
     "samples, so several matches often come from one study."),
    ("Cohort",
     "All samples from one study, organ and mission arm, such as every flight "
     "animal's liver, searched together. Pooling gives a steadier answer than "
     "one animal."),
    ("Disease labels",
     "Matches whose GEO records name a disease or a healthy control, counted "
     "against what is usual for their tissue and species."),
)


def _entry(key: str, title: str, body: Any, *, href: str | None = None,
           action: str | None = None, primary: bool = False) -> html.Component:
    """One way in. A link where it goes somewhere, a button where it acts."""
    cls = "welcome-entry" + (" is-primary" if primary else "")
    children = [
        html.Span(title, className="welcome-entry-title"),
        html.Span(body, className="welcome-entry-body"),
    ]
    if href is not None:
        return html.A(children, href=href, className=cls,
                      id=f"welcome-{key}", **{"data-welcome-entry": key})
    return html.Button(children, type="button", className=cls,
                       id=f"welcome-{key}",
                       **{"data-welcome-entry": key, "data-welcome-action": action})


def build_welcome() -> html.Dialog:
    """The welcome card, closed."""
    return html.Dialog(
        id="welcome", className="welcome",
        **{"aria-labelledby": "welcome-title",
           "aria-describedby": "welcome-lead"},
        children=[
            html.Div(className="welcome-head", children=[
                html.P("NASA Ames · Space Biosciences", className="welcome-kicker"),
                html.Button(type="button", className="guide-close welcome-close",
                            **{"aria-label": "Close"}),
            ]),
            html.Div(className="welcome-body", children=[
                html.H2("Find Earth experiments that resemble a spaceflight sample",
                        id="welcome-title", className="welcome-title"),
                html.P(
                    id="welcome-lead", className="welcome-lead",
                    children=(
                        "Pick an RNA-seq sample from a NASA space mission. Bridge RNA "
                        "ranks the 940,455 public Earth samples whose gene activity "
                        "looks most like it, so you can see which tissues, studies "
                        "and conditions on Earth resemble what spaceflight did."
                    ),
                ),
                html.Div(className="welcome-entries", children=[
                    _entry("example", "See an example",
                           [f"{EXAMPLE_LABEL} (",
                            html.Span(EXAMPLE_STUDY, className="welcome-nowrap"),
                            "). Runs a search and shows the results."],
                           href=example_href(), primary=True),
                    _entry("search", "Search a spaceflight sample",
                           "Choose a study and a sample from OSDR.",
                           action="search"),
                    _entry("upload", "Upload my own counts",
                           "Score a mouse RNA-seq counts file against the same "
                           "Earth samples.",
                           action="upload"),
                    _entry("map", "Explore the map",
                           "All 942,563 samples from both collections, drawn as "
                           "one picture.",
                           action="map"),
                ]),
                html.Details(className="welcome-glossary", children=[
                    html.Summary("Words this tool uses"),
                    html.Dl(className="welcome-terms", children=[
                        item
                        for term, meaning in GLOSSARY
                        for item in (html.Dt(term), html.Dd(meaning))
                    ]),
                ]),
            ]),
            html.Div(className="welcome-foot", children=[
                html.P("Reopen this any time from Getting started.",
                       className="welcome-note"),
                html.Button(
                    "Take the full tour", type="button",
                    className="btn-secondary welcome-tour",
                    **{"data-guide-open": ""},
                ),
            ]),
        ],
    )


def welcome_button() -> html.Button:
    """The header's "Getting started". Opened by `assets/welcome.js` through
    event delegation, because the header is rebuilt on every route change."""
    return html.Button(
        type="button", className="app-guide-btn",
        **{"data-welcome-open": "", "aria-haspopup": "dialog"},
        children=[
            html.Span("?", className="app-guide-icon", **{"aria-hidden": "true"}),
            html.Span("Getting started", className="app-guide-text"),
        ],
    )
