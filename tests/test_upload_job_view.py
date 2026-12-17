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
    # The same state follows a search run after the result was shown and a
    # reload, so the card must not claim the search ran while this one did.
    assert "A later search is in the table" in waiting and "while this one" not in waiting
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
    # The link wins, and a link this tab did not submit carries no cancel secret.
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


# --- the hand-off: which result is on screen ----------------------------------
#
# The gate is JavaScript, so it is run in Node against the file the app serves.
# Each case is one of the orderings Codex's review constructed.

import shutil  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

GATE_JS = Path(__file__).resolve().parents[1] / "assets" / "upload-jobs.js"
NO_UPDATE = "__no_update__"


def _hand_off(result, state, stamp, hits):
    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    script = f"""
        globalThis.window = globalThis;
        window.dash_clientside = {{no_update: "{NO_UPDATE}"}};
        globalThis.document = {{querySelectorAll: () => [], addEventListener: () => {{}}}};
        globalThis.setInterval = () => 0;
        require({json.dumps(str(GATE_JS))});
        const out = window.dash_clientside.uploadJobs.handOff(
            {json.dumps(result)}, {json.dumps(state)}, {json.dumps(stamp)}, {json.dumps(hits)});
        process.stdout.write(JSON.stringify(out));
    """
    done = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


A = "A" * 22
RESULT_A = {"id": A, "payload": {"job_id": A, "hits": []}}
SEARCH_B = {"sample_id": "OSD-1|x", "hits": [], "searched_at": 2.0}


def test_nothing_searched_since_submission_shows_the_upload():
    payload, state = _hand_off(RESULT_A, {"id": A, "hits_stamp": 100}, 100, SEARCH_B)
    assert payload == RESULT_A["payload"] and state["handoff"] == "done"


def test_a_search_after_submission_is_never_overwritten():
    payload, state = _hand_off(RESULT_A, {"id": A, "hits_stamp": 100}, 250, SEARCH_B)
    assert payload == NO_UPDATE and state["handoff"] == "waiting"


def test_a_search_after_a_link_was_opened_is_never_overwritten():
    """Opening a link is asking for it then, not for ever (Codex #4)."""
    state = {"id": A, "origin": "link", "hits_stamp": 100}
    payload, state = _hand_off(RESULT_A, state, 250, SEARCH_B)
    assert payload == NO_UPDATE and state["handoff"] == "waiting"


def test_a_result_already_on_screen_is_recognised_not_rewritten():
    payload, state = _hand_off(RESULT_A, {"id": A, "hits_stamp": 100}, 250,
                               RESULT_A["payload"])
    assert payload == NO_UPDATE and state["handoff"] == "done"


def test_a_page_load_asks_again_whether_the_result_is_on_screen(jobs_dir, staged):
    """A reload between the offer and the gate used to lose the result for
    good (Codex #10); reopening a link after another search used to show the
    job's card over the other search's matches (Codex #9)."""
    job = _submit(staged)
    s = U.store()
    s.claim_next(U.KIND)
    s.finish(job.id, J.SUCCEEDED, summary="ok")
    settled = {"id": job.id, "hits_stamp": 1, "handoff": "done"}
    state, _, keep = V.next_state(settled, job.id, hits_stamp=9, navigated=True)
    assert "handoff" not in state and not keep
    # Between polls of the same page nothing is reopened.
    state, _, _ = V.next_state(settled, job.id, hits_stamp=9, navigated=False)
    assert state["handoff"] == "done"


def test_a_linked_job_records_when_it_was_opened_and_the_tabs_secret(jobs_dir, staged):
    job = _submit(staged)
    other = "B" * 22
    state = {"id": other, "secret": "s-b", "secrets": {job.id: job.cancel_secret, other: "s-b"}}
    state, _, _ = V.next_state(state, job.id, hits_stamp=77)
    assert state["hits_stamp"] == 77 and state["origin"] == "link"
    # This tab submitted it earlier, so it can still cancel it (Codex #18).
    assert state["secret"] == job.cancel_secret
    stranger, _, _ = V.next_state({}, job.id, hits_stamp=77)
    assert "secret" not in stranger


def test_a_result_gone_between_poll_and_read_says_so(jobs_dir, staged, monkeypatch):
    """Swept or damaged after the snapshot: an ended card, not a false success."""
    job = _submit(staged)
    s = U.store()
    s.claim_next(U.KIND)
    s.finish(job.id, J.SUCCEEDED, summary="ok")
    assert V._gone({"id": job.id})["snap"]["status"] == "missing"
    assert "not valid, or its result has expired" in _text(V.render_card(V._gone({"id": job.id})))


def test_the_recent_list_drops_jobs_that_are_gone_or_expired(jobs_dir, staged, monkeypatch):
    live = _submit(staged)
    old = _submit(staged)
    s = U.store()
    for j in (live, old):
        s.claim_next(U.KIND)
        s.finish(j.id, J.SUCCEEDED, summary="ok")
    entries = [{"id": live.id}, {"id": old.id}, {"id": "Z" * 22}, "junk"]
    assert [e["id"] for e in V.live_history(entries)] == [live.id, old.id]
    later = s.get(old.id).finished_at + U.RETENTION_S + 1
    with s._transaction() as con:
        con.execute("UPDATE jobs SET finished_at=? WHERE id=?", (later - 10, live.id))
    monkeypatch.setattr(U.time, "time", lambda: later)
    assert [e["id"] for e in V.live_history(entries)] == [live.id]


def test_a_job_that_expires_on_the_card_redraws_the_recent_list():
    """Codex: "missing" did not count as a change, so an expired job stayed listed."""
    assert V._status_changed({"snap": {"status": "missing"}})
    assert not V._status_changed({"snap": {"status": J.RUNNING}})


# --- the estimate admits an overrun ------------------------------------------


def _estimate_span(elapsed, typical):
    span = V._estimate(elapsed, typical)
    return span.children if span is not None else None


def test_the_estimate_reads_usual_until_the_search_runs_past_it():
    assert _estimate_span(5.0, 19.0) == " · usually about 19 s"
    assert _estimate_span(25.0, 19.0) == " · taking longer than the usual 19 s"
    assert _estimate_span(5.0, None) is None


def test_the_browser_switches_the_estimate_when_its_clock_passes_it():
    """The card is redrawn only on a stage change, so the browser has to do it:
    on 2026-12-17 a 22 s embed read "usually about 19 s" at 0:25."""
    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    span = V._estimate(17.0, 19.0)
    attrs = {k: v for k, v in span.to_plotly_json()["props"].items() if k.startswith("data-")}
    script = f"""
        globalThis.window = globalThis;
        window.dash_clientside = {{}};
        let now = 1000000;
        Date.now = () => now;
        const attrs = {json.dumps(attrs)};
        const el = {{textContent: {json.dumps(span.children)}, getAttribute: (k) => attrs[k]}};
        globalThis.document = {{
          querySelectorAll: (q) => q === "[data-estimate-base]" ? [el] : [],
          addEventListener: () => {{}},
        }};
        let tick = null;
        globalThis.setInterval = (fn) => {{ tick = fn; return 0; }};
        require({json.dumps(str(GATE_JS))});
        const seen = [];
        tick(); seen.push(el.textContent);
        now += 1000; tick(); seen.push(el.textContent);
        now += 2000; tick(); seen.push(el.textContent);
        process.stdout.write(JSON.stringify(seen));
    """
    done = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout) == [
        " · usually about 19 s", " · usually about 19 s",
        " · taking longer than the usual 19 s"]


def test_two_searches_of_one_column_are_told_apart_in_the_recent_list(jobs_dir, staged):
    """On 2026-12-17 two rows read "osdr_upload_example.csv · ..._M23 / Ready ·
    Dec 17" and nothing said which was which."""
    first = _submit(staged, topk=5, scoring="whitened")
    second = _submit(staged, topk=1000, scoring="cosine")
    s = U.store()
    for job in (first, second):
        s.claim_next(U.KIND)
        s.finish(job.id, J.SUCCEEDED, summary="ok")
    a, b = (V.history_meta(s.get(j.id)) for j in (first, second))
    assert a.startswith("5 matches · Ready · ") and "plain cosine" not in a
    assert b.startswith("1,000 matches · plain cosine · Ready · ")
    assert V.fmt_when(0) == "" and ", " in V.fmt_when(1_797_000_000)
    assert "1,000 matches" in _text(V.render_history(
        [{"id": second.id, "filename": "counts.csv", "column": "S1"}]))


# --- the step list stays findable ---------------------------------------------
#
# Reported 2026-12-17: on a 1440 x 900 screen the card's steps sat at 868-989 px,
# under the fold of the rail, so the reader saw a search start and none of it.


def test_the_matches_strip_says_which_step_of_how_many(jobs_dir, staged):
    job = _submit(staged)
    s = U.store()
    s.claim_next(U.KIND)
    s.set_stage(job.id, "encode")
    strip, _ = V.render_strip({"id": job.id, "snap": U.snapshot(job.id)})
    assert "Embedding the sample (step 3 of 5)" in _text(strip)


def _reveal(cards):
    """Run the reveal against a fake DOM; return how often each card scrolled."""
    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    script = f"""
        globalThis.window = globalThis;
        window.dash_clientside = {{}};
        window.matchMedia = () => ({{matches: false}});
        const scrolled = {{}};
        let current = null;
        globalThis.document = {{
          body: {{}},
          querySelector: (q) => q === ".job-card.is-active[data-job]" ? current : null,
          querySelectorAll: () => [],
          addEventListener: () => {{}},
        }};
        let observer = null;
        globalThis.MutationObserver = function (fn) {{
          observer = fn; this.observe = () => {{}};
        }};
        globalThis.setInterval = () => 0;
        require({json.dumps(str(GATE_JS))});
        for (const id of {json.dumps(cards)}) {{
          current = id === null ? null : {{
            getAttribute: () => id,
            scrollIntoView: (opts) => {{ scrolled[id] = (scrolled[id] || 0) + 1;
                                       scrolled.block = opts.block; }},
          }};
          observer();
        }}
        process.stdout.write(JSON.stringify(scrolled));
    """
    done = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def test_a_new_job_card_is_scrolled_into_view_once():
    # Redraws of the same job (every stage change) leave the rail alone; the
    # next job is revealed again; no card at all is not an error.
    seen = _reveal([None, "A", "A", "A", None, "B", "B"])
    assert seen == {"A": 1, "B": 1, "block": "nearest"}


def test_the_geo_stage_says_its_ceiling_until_it_is_done(jobs_dir, staged):
    job = _submit(staged, enrich=True)
    s = U.store()
    s.claim_next(U.KIND)
    s.set_stage(job.id, "rank")
    card = _text(V.render_card({"id": job.id, "snap": U.snapshot(job.id)}))
    assert "Fetching GEO and PubMed records (up to 10 min)" in card
