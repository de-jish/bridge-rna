"""The guided example under the empty match table, and `?k=` in the address.

The browser behaviour (the link pressing Search at 30 matches, an exact
`?k=`) is checked in tests/e2e_help_check.py. Design: docs/onboarding-clarity.md.
"""
from __future__ import annotations

from pathlib import Path
from urllib.parse import parse_qs, urlparse

from bridge_rna import example

ROOT = Path(__file__).resolve().parent.parent


def test_the_example_is_a_retrievable_sample_and_a_full_page_link():
    from dash import html

    from bridge_rna import layout as rna_layout
    from bridge_rna import results_view
    from bridge_rna.retrieval import TIER_UNAVAILABLE, sample_tier
    from bridge_rna.util import _safe_str

    href = example.example_href()
    query = parse_qs(urlparse(href).query)
    assert query["q"] == [example.EXAMPLE_SAMPLE]
    assert query["example"] == ["1"]
    assert query["k"] == [str(example.EXAMPLE_MATCHES)]
    df = rna_layout.samples_df
    row = df.loc[df["sample_id"].astype(str) == example.EXAMPLE_SAMPLE]
    assert not row.empty, "the example sample left the catalogue"
    r = row.iloc[0]
    assert _safe_str(r["study_id"]) == example.EXAMPLE_STUDY
    tier = sample_tier(_safe_str(r["sample_id"]), _safe_str(r["sample_name"]),
                       _safe_str(r.get("counts_path")), _safe_str(r.get("condition")))
    # Cached on the real corpus; the test fixtures carry no embedding cache,
    # so here it can only be shown to be retrievable at all.
    assert tier != TIER_UNAVAILABLE
    # Offered under the empty table, as a plain link so a page already on
    # OSD-714 still sets the sample.
    links = [c for c in _walk(results_view.no_results_yet()) if isinstance(c, html.A)]
    assert links and links[0].href == href


def test_a_k_in_the_address_sets_the_match_count():
    from bridge_rna.results_view import MATCH_COUNT_MAX, requested_k

    assert requested_k("?q=x&k=30&example=1") == 30
    # Exact, not slider-rounded.
    assert requested_k("?k=339") == 339
    assert requested_k("?k=999999") == MATCH_COUNT_MAX
    assert requested_k("?k=" + "9" * 400) == MATCH_COUNT_MAX
    assert requested_k("?k=1") == 3
    # Only whole numbers: Python and the browser would round 30.5 differently.
    for raw in ("abc", "30.5", "1e309", "-5", ""):
        assert requested_k("?k=" + raw) is None, raw
    assert requested_k("?q=x") is None and requested_k(None) is None


def test_a_number_too_large_for_a_float_falls_back_rather_than_raising():
    from bridge_rna.results_view import MATCH_COUNT_DEFAULT, clamp_match_count

    assert clamp_match_count("1e309") == MATCH_COUNT_DEFAULT
    assert clamp_match_count(float("inf")) == MATCH_COUNT_DEFAULT


def test_the_example_runner_is_wired_to_the_sample_and_the_address():
    import app as shell

    built = shell.build_app()
    callbacks = built.callback_map
    key = next(k for k in callbacks if "example-store.data" in k)
    spec = callbacks[key]
    assert _inputs(spec) == ["sample-dropdown.value", "topk-input.value"]
    assert [f"{s['id']}.{s['property']}" for s in spec["state"]] == ["url.search"]
    # `?k=` reaches the box by a callback, since the layout request carries
    # no query string. One writer, the box: the slider follows it through
    # sync_match_count, so its own rounding can never overwrite an exact k.
    from_address = [k for k in callbacks if _inputs(callbacks[k]) == ["url.search"]
                    and "topk" in k]
    assert len(from_address) == 1 and "topk-slider" not in from_address[0]
    js = (ROOT / "assets" / "example.js").read_text()
    assert "runExample" in js and "search-button" in js and "replaceState" in js


def _inputs(spec) -> list[str]:
    return [f"{i['id']}.{i['property']}" for i in spec["inputs"]]


def _walk(node):
    yield node
    children = getattr(node, "children", None)
    if children is None:
        return
    if not isinstance(children, (list, tuple)):
        children = [children]
    for child in children:
        if hasattr(child, "to_plotly_json"):
            yield from _walk(child)
