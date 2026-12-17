"""The upload job card, the Matches strip, the recent list and the poll.

Rendered through the same functions the callbacks call, against a real job
table in a temporary directory, so a state the card cannot draw fails here.
"""

from __future__ import annotations

import json

import pytest

from bridge_rna import jobs as J
from bridge_rna import upload_job_view as V
from bridge_rna import upload_jobs as U


@pytest.fixture
def jobs_dir(tmp_path, monkeypatch):
    monkeypatch.setenv(U.JOBS_DIR_ENV, str(tmp_path / "jobs"))
    monkeypatch.setattr(U, "ensure_consumer", lambda: None)
    return tmp_path / "jobs"


@pytest.fixture
def staged(tmp_path):
    p = tmp_path / "upload_abc.csv"
    p.write_text("gene,S1\nENSMUSG00000000001,5\n")
    return p


def _submit(staged, **kw):
    params = dict(filename="counts.csv", column="S1", topk=50, scoring="cosine",
                  enrich=False, entrez_email="a@b.c")
    params.update(kw)
    return U.submit(staged, **params)


def _text(component) -> str:
    """Every string in a rendered tree, joined, for asserting on copy."""
    return json.dumps(component.to_plotly_json() if hasattr(component, "to_plotly_json")
                      else component, default=lambda c: c.to_plotly_json())


def test_the_url_carries_the_job_and_keeps_every_other_parameter():
    jid = "A" * 22
    assert V.job_from_search(f"?job={jid}") == jid
    assert V.job_from_search("?job=../../etc") is None
    assert V.job_from_search(None) is None
    assert V.search_with_job("?q=OSD-1%7Cx", jid) == f"?q=OSD-1%7Cx&job={jid}"
    assert V.search_with_job(f"?q=x&job={jid}", None) == "?q=x"
    assert V.search_with_job(f"?job={jid}", None) == ""


def test_durations_read_as_a_person_would_say_them():
    assert V.fmt_seconds(0.43) == "0.4 s"
    assert V.fmt_seconds(21.4) == "21 s"
    assert V.fmt_seconds(65) == "1 min 5 s"
    assert V.fmt_seconds(120) == "2 min"
    assert V.fmt_clock(7.9) == "0:07"
    assert V.fmt_clock(102) == "1:42"


def test_a_queued_job_says_how_many_are_ahead_and_offers_cancel(jobs_dir, staged):
    first = _submit(staged)
    second = _submit(staged)
    state = {"id": second.id, "secret": second.cancel_secret, "snap": U.snapshot(second.id)}
    card = _text(V.render_card(state))
    assert "Upload search queued" in card and "1 search ahead" in card
    assert "Cancel search" in card and "keeps running if you close the page" in card
    assert f"/?job={second.id}" in card
    strip, style = V.render_strip(state)
    assert style == {} and "queued, 1 ahead" in _text(strip)
    # A reader who opened someone's link holds no secret, so sees no Cancel.
    assert "Cancel search" not in _text(V.render_card({"id": first.id,
                                                       "snap": U.snapshot(first.id)}))


def test_a_running_job_marks_each_stage_done_current_or_pending(jobs_dir, staged):
    job = _submit(staged)
    s = U.store()
    s.claim_next(U.KIND)
    s.set_stage(job.id, "genes")
    s.set_stage(job.id, "model")
    card = _text(V.render_card({"id": job.id, "secret": "x", "snap": U.snapshot(job.id)}))
    assert card.index("Reading counts and mapping genes") < card.index("Loading the model") \
        < card.index("Embedding the sample") < card.index("Ranking the reference samples")
    assert '"job-stage is-done"' in card and '"job-stage is-current"' in card
    assert '"job-stage is-pending"' in card
    assert "data-elapsed-base" in card
    assert "Fetching GEO" not in card  # enrichment was not asked for


def test_enrichment_and_reuse_change_the_planned_stages():
    assert V.planned_stages({"stages": [], "enrich": True}) == [
        "genes", "model", "encode", "rank", "enrich", "save"]
    assert V.planned_stages({"stages": [{"key": "reuse"}]}) == ["reuse", "rank", "save"]


def test_finished_failed_cancelled_and_missing_cards(jobs_dir, staged):
    job = _submit(staged)
    s = U.store()
    s.claim_next(U.KIND)
    s.finish(job.id, J.SUCCEEDED, summary="Retrieved 50 hits.")
    done = _text(V.render_card({"id": job.id, "snap": U.snapshot(job.id)}))
    assert "Upload search finished" in done and "Saved until" in done
    assert "Show these results" not in done
    # The summary sits in the status line once shown, so the card does not repeat it.
    assert "Retrieved 50 hits" not in done
    waiting = _text(V.render_card({"id": job.id, "handoff": "waiting",
                                   "snap": U.snapshot(job.id)}))
    assert "Show these results" in waiting and "Retrieved 50 hits" in waiting
    assert V.render_strip({"id": job.id, "snap": U.snapshot(job.id)}) == (None, {"display": "none"})

    failed = _submit(staged)
    s.claim_next(U.KIND)
    s.finish(failed.id, J.FAILED, error="No mouse orthologs mapped.", error_detail="trace")
    card = _text(V.render_card({"id": failed.id, "snap": U.snapshot(failed.id)}))
    assert "Upload search failed" in card and "No mouse orthologs mapped." in card

    cancelled = _submit(staged)
    s.request_cancel(cancelled.id, cancelled.cancel_secret)
    assert "Nothing was saved" in _text(V.render_card({"id": cancelled.id,
                                                       "snap": U.snapshot(cancelled.id)}))

    missing = _text(V.render_card({"id": "Z" * 22, "snap": U.snapshot("Z" * 22)}))
    assert "not valid, or its result has expired" in missing
    assert V.render_card(None) is None


def test_the_poll_adopts_a_linked_job_and_stops_once_it_ends(jobs_dir, staged):
    job = _submit(staged)
    state, changed, keep = V.next_state({"id": "B" * 22, "secret": "mine"}, job.id)
    # The link wins, and a link carries no cancel secret.
    assert state["id"] == job.id and state["origin"] == "link" and "secret" not in state
    assert changed and keep
    again, changed, keep = V.next_state(state, job.id)
    assert not changed and keep
    s = U.store()
    s.claim_next(U.KIND)
    s.finish(job.id, J.SUCCEEDED, summary="ok")
    final, changed, keep = V.next_state(again, job.id)
    assert changed and not keep and final["snap"]["status"] == J.SUCCEEDED
    assert V.next_state(None, None) == (None, False, False)


def test_the_recent_list_drops_jobs_that_were_swept(jobs_dir, staged):
    kept = _submit(staged, filename="kept.csv")
    history = V.remember(None, kept)
    history = [{"id": "C" * 22, "filename": "gone.csv"}] + history
    text = _text(V.render_history(history))
    assert "kept.csv" in text and "gone.csv" not in text
    assert f"/?job={kept.id}" in text
    assert V.render_history([]) is None
    # Newest first, no duplicates, capped.
    for _ in range(V.HISTORY_LIMIT + 2):
        history = V.remember(history, kept)
    assert [e["id"] for e in history].count(kept.id) == 1


def test_the_announcement_is_the_state_title_and_never_a_clock(jobs_dir, staged):
    job = _submit(staged)
    state = {"id": job.id, "snap": U.snapshot(job.id)}
    assert V.announcement(state) == "Upload search queued"
    assert V.announcement(None) == ""
