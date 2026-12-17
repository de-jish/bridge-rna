"""What an upload job looks like while it runs, and the callbacks that follow it.

The job itself is `upload_jobs`; this is its face. Three surfaces show it:

- **the job card** in the rail, under the action buttons, on every mode tab:
  the stages that actually ran with each one's measured time, the current
  stage's elapsed time, the link that reopens the job, and Cancel;
- **a one-line strip** in the Matches panel, where the results will land;
- **recent upload searches** in the Upload panel, from this browser's local
  storage, so a closed tab with a lost link is still one click away.

State flows one way. The shell's poll (`poll_job`) reads the job table and
writes a snapshot into `job-store`; everything here renders from that store,
so a poll that lands on either Gunicorn worker produces the same page. The
finished result reaches `hits-store` through a clientside gate
(`assets/upload-jobs.js`) that checks, in the browser and at that instant,
that no newer search has been run since this one was submitted.
"""

from __future__ import annotations

import time
from datetime import datetime
from typing import Any
from urllib.parse import parse_qs, urlencode

from dash import ClientsideFunction, Input, Output, State, ctx, html, no_update

from . import jobs as J
from . import scoring as S
from . import upload_jobs as U
from .panels import build_status_banner

# What the card's title says in each state.
TITLES = {
    J.QUEUED: "Upload search queued",
    J.RUNNING: "Upload search running",
    J.SUCCEEDED: "Upload search finished",
    J.FAILED: "Upload search failed",
    J.CANCELLED: "Upload search cancelled",
    "missing": "Upload search not found",
}
STATUS_WORDS = {J.QUEUED: "Queued", J.RUNNING: "Running", J.SUCCEEDED: "Ready",
                J.FAILED: "Failed", J.CANCELLED: "Cancelled"}

HISTORY_LIMIT = 5
POLL_MS = 1500

# Fields of a snapshot that change on every poll by themselves. They are left
# out when deciding whether a poll changed anything, so an unchanged job does
# not re-render the card every 1.5 s; the browser ticks the clock instead.
_CLOCK_FIELDS = ("elapsed", "waited", "typical", "stages")


# --- the URL -----------------------------------------------------------------


def job_from_search(search: str | None) -> str | None:
    """The job id a `?job=` link names, if it is a well-formed one."""
    value = (parse_qs((search or "").lstrip("?")).get("job") or [""])[0]
    return value if J.valid_job_id(value) else None


def search_with_job(search: str | None, job_id: str | None) -> str:
    """The query string with `job` set (or removed), every other parameter kept."""
    params = {k: v for k, v in parse_qs((search or "").lstrip("?")).items() if k != "job"}
    if job_id:
        params["job"] = [job_id]
    query = urlencode(params, doseq=True)
    return f"?{query}" if query else ""


def job_link(job_id: str) -> str:
    """The absolute link to a job, as the reader's own browser addressed this server."""
    try:
        from flask import request

        base = request.host_url.rstrip("/")
    except Exception:  # outside a request (tests)
        base = ""
    return f"{base}/?job={job_id}"


# --- formatting --------------------------------------------------------------


def fmt_seconds(seconds: float) -> str:
    """A finished stage's duration: "0.4 s", "12 s", "1 min 5 s"."""
    if seconds < 10:
        return f"{seconds:.1f} s"
    if seconds < 60:
        return f"{seconds:.0f} s"
    m, s = divmod(int(round(seconds)), 60)
    return f"{m} min {s} s" if s else f"{m} min"


def fmt_clock(seconds: float) -> str:
    """A running clock: "0:07", "1:42". The browser keeps it ticking."""
    m, s = divmod(int(max(seconds, 0)), 60)
    return f"{m}:{s:02d}"


def fmt_day(epoch: float | None) -> str:
    if not epoch:
        return ""
    d = datetime.fromtimestamp(epoch)
    return f"{d:%b} {d.day}"


def fmt_when(epoch: float | None) -> str:
    """When a search was submitted, to the minute: "Dec 17, 14:42".

    The day alone left two searches of one file and column on one day
    indistinguishable in the recent list.
    """
    if not epoch:
        return ""
    d = datetime.fromtimestamp(epoch)
    return f"{d:%b} {d.day}, {d:%H:%M}"


def history_meta(job: J.Job) -> str:
    """What tells two searches of the same column apart: depth, scoring, time."""
    k = job.params.get("topk")
    parts = [f"{k:,} match{'es' if k != 1 else ''}" if isinstance(k, int) else "",
             "plain cosine" if job.params.get("scoring") == S.COSINE else "",
             STATUS_WORDS.get(job.status, job.status), fmt_when(job.created_at)]
    return " · ".join(p for p in parts if p)


def _ticking(seconds: float, className: str) -> html.Span:
    """A clock the browser advances each second from this base (`upload-jobs.js`)."""
    return html.Span(fmt_clock(seconds), className=className,
                     **{"data-elapsed-base": f"{seconds:.1f}"})


def _estimate(elapsed: float, typical: float | None) -> html.Span | None:
    """How long a search usually takes, until this one has run past it.

    The card is redrawn only when a stage changes, so a search that overruns
    inside one stage would go on reading "usually about 19 s" at 0:40. The
    browser switches the text when the clock passes the estimate
    (`upload-jobs.js`); both wordings are rendered here so the two never differ.
    """
    if not typical:
        return None
    usual = f" · usually about {fmt_seconds(typical)}"
    over = f" · taking longer than the usual {fmt_seconds(typical)}"
    return html.Span(over if elapsed > typical else usual, className="job-estimate",
                     **{"data-estimate-base": f"{elapsed:.1f}", "data-typical": f"{typical:.1f}",
                        "data-usual": usual, "data-over": over})


# --- the job card ------------------------------------------------------------


def planned_stages(snap: dict[str, Any]) -> list[str]:
    """The stages this job will pass through, in order.

    Reuse is only known once it happens, so until then the plan is the embed.
    """
    seen = [s["key"] for s in snap.get("stages", [])]
    head = ["reuse"] if "reuse" in seen else list(U.EMBED_STAGES)
    return head + ["rank"] + (["enrich"] if snap.get("enrich") else []) + ["save"]


def _stage_list(snap: dict[str, Any]) -> html.Ol:
    done = {s["key"]: s["seconds"] for s in snap.get("stages", [])}
    current = snap.get("stage") if snap.get("status") == J.RUNNING else None
    items = []
    for key in planned_stages(snap):
        label = U.STAGE_LABELS.get(key, key)
        if key == "enrich" and key not in done:
            # The one stage whose length depends on another server: say its
            # ceiling up front (measured 610 s at 1,000 matches, 2026-12-17).
            label += f" (up to {fmt_seconds(snap.get('enrich_limit') or U.ENRICH_LIMIT_S)})"
        if key == current:
            items.append(html.Li(className="job-stage is-current", children=[
                html.Span(className="job-stage-mark", **{"aria-hidden": "true"}),
                html.Span(label, className="job-stage-label"),
                _ticking(done.get(key, 0.0), "job-stage-time"),
            ]))
        elif key in done:
            items.append(html.Li(className="job-stage is-done", children=[
                html.Span(className="job-stage-mark", **{"aria-hidden": "true"}),
                html.Span(label, className="job-stage-label"),
                html.Span(fmt_seconds(done[key]), className="job-stage-time"),
            ]))
        else:
            items.append(html.Li(className="job-stage is-pending", children=[
                html.Span(className="job-stage-mark", **{"aria-hidden": "true"}),
                html.Span(label, className="job-stage-label"),
            ]))
    return html.Ol(items, className="job-stages", **{"aria-label": "Stages"})


def _link_block(job_id: str, sentence: str, action: Any = None) -> html.Div:
    """The job's link, Copy link, and the card's one other action beside it."""
    return html.Div(className="job-link", children=[
        html.P(sentence, className="job-link-note"),
        html.Code(job_link(job_id), id="job-link-text", className="job-link-text"),
        html.Div(className="job-actions", children=[
            html.Button("Copy link", className="btn-secondary btn-compact job-copy",
                        type="button", **{"data-copy-from": "job-link-text"}),
            action,
        ]),
    ])


def _dismiss() -> html.Button:
    return html.Button("Dismiss", id="job-dismiss", n_clicks=0, className="btn-ghost btn-compact")


def render_card(state: dict[str, Any] | None) -> Any:
    """The rail's job card for one job-store state, or nothing."""
    if not state or not state.get("id"):
        return None
    snap = state.get("snap") or {"status": J.QUEUED, "stages": []}
    status = snap.get("status", J.QUEUED)
    job_id = state["id"]
    file_line = " · ".join(x for x in (snap.get("filename"), snap.get("column")) if x)
    head = html.Div(className="job-card-head", children=[
        html.H3(TITLES.get(status, "Upload search"), className="job-card-title"),
        html.P(file_line, className="job-card-file") if file_line else None,
    ])

    if status == "missing":
        return html.Section(className="job-card is-ended", **{"data-job": job_id}, children=[
            head,
            html.P(f"This link is not valid, or its result has expired. Upload "
                   f"searches are kept for {U.RETENTION_DAYS:g} days.", className="job-card-note"),
            _dismiss(),
        ])

    if status in J.ACTIVE:
        if status == J.QUEUED:
            ahead = int(snap.get("ahead") or 0)
            timing = [html.Span("Waiting "), _ticking(snap.get("waited") or 0.0, "job-clock"),
                      html.Span(f" · {ahead} search{'es' if ahead != 1 else ''} ahead"
                                if ahead else "")]
        else:
            elapsed = snap.get("elapsed") or 0.0
            timing = [_ticking(elapsed, "job-clock"), html.Span(" elapsed"),
                      _estimate(elapsed, snap.get("typical"))]
        cancel = None
        if state.get("secret"):
            cancel = html.Button(
                "Cancelling..." if snap.get("cancel_requested") else "Cancel search",
                id="job-cancel", n_clicks=0, className="btn-ghost btn-compact job-cancel",
                disabled=bool(snap.get("cancel_requested")))
        return html.Section(className="job-card is-active", **{"data-job": job_id}, children=[
            head,
            _stage_list(snap),
            html.P(timing, className="job-card-meta"),
            _link_block(job_id, "This search keeps running if you close the page. "
                                "Open this link to come back to it.", cancel),
        ])

    if status == J.SUCCEEDED:
        kept = fmt_day(snap.get("expires_at"))
        show = None
        if state.get("handoff") == "waiting":
            show = html.Div(className="job-card-ready", children=[
                # All the gate knows is that a later search is in the table:
                # it may have run while this job did, or after its results
                # were shown and before a reload. Say only that.
                html.P("A later search is in the table, so these results are "
                       "not shown.", className="job-card-note"),
                html.Button("Show these results", id="job-show-results", n_clicks=0,
                            className="btn-secondary btn-compact"),
            ])
        took = sum(st.get("seconds", 0.0) for st in snap.get("stages", []))
        # Once its results are in the table, the job's summary is the status
        # line under this card (`announce_result`), where every other search
        # says what ran; repeating it here would leave two summaries on screen,
        # one of them stale after the next search.
        summary = (build_status_banner(snap.get("summary") or "Finished.", kind="good")
                   if show is not None else None)
        return html.Section(className="job-card is-done", **{"data-job": job_id}, children=[
            head,
            summary,
            show,
            html.Details(className="job-card-details", children=[
                html.Summary(f"Took {fmt_seconds(took)}"),
                _stage_list(snap),
            ]),
            _link_block(job_id, f"Saved until {kept}. This link reopens the result."
                        if kept else "This link reopens the result.", _dismiss()),
        ])

    # Failed or cancelled.
    body = (build_status_banner(snap.get("error") or "The search failed.", kind="error",
                                detail=snap.get("error_detail") or None)
            if status == J.FAILED else
            html.P("Stopped before it finished. Nothing was saved.", className="job-card-note"))
    return html.Section(className="job-card is-ended", **{"data-job": job_id}, children=[
        head, body,
        _dismiss(),
    ])


def announcement(state: dict[str, Any] | None) -> str:
    """What a screen reader hears when the job changes state: its title, once.

    The card is redrawn whole on each change, so a live region inside it is a
    new node every time and is not reliably announced; this text goes to one
    persistent region beside it instead. The clocks are never in it.
    """
    snap = (state or {}).get("snap") or {}
    if not state or not state.get("id") or not snap:
        return ""
    return TITLES.get(snap.get("status"), "")


def render_strip(state: dict[str, Any] | None) -> tuple[Any, dict[str, str]]:
    """The Matches panel's one-line signal that an upload search is under way."""
    hidden = {"display": "none"}
    snap = (state or {}).get("snap") or {}
    status = snap.get("status")
    if not state or status not in J.ACTIVE:
        return None, hidden
    if status == J.QUEUED:
        ahead = int(snap.get("ahead") or 0)
        text = "Upload search queued" + (f", {ahead} ahead" if ahead else "")
        clock = snap.get("waited") or 0.0
    else:
        text = "Upload search running: " + U.STAGE_LABELS.get(snap.get("stage"), "starting")
        plan = planned_stages(snap)
        if snap.get("stage") in plan:
            # The full list is on the card; this says where in it the job is,
            # because on a laptop screen the card can sit below the fold.
            text += f" (step {plan.index(snap['stage']) + 1} of {len(plan)})"
        clock = snap.get("elapsed") or 0.0
    return [
        html.Span(className="job-strip-bar", **{"aria-hidden": "true"}),
        html.Span(text, className="job-strip-text"),
        html.Span(_ticking(clock, "job-strip-clock"), **{"aria-hidden": "true"}),
    ], {}


def live_history(entries: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """The entries whose jobs still exist and have not passed their retention.

    What is dropped here is dropped from local storage too (`draw_history`),
    so a filename and a link do not outlive the result they point to.
    """
    s = U.store()
    live = []
    for e in (entries or [])[:HISTORY_LIMIT]:
        job_id = e.get("id") if isinstance(e, dict) else None
        job = s.get(job_id) if J.valid_job_id(job_id) else None
        if job is not None and not U._expired(job):
            live.append(e)
    return live


def render_history(entries: list[dict[str, Any]] | None) -> Any:
    """Recent upload searches started from this browser, newest first."""
    rows = []
    s = U.store()
    for e in live_history(entries):
        job_id = e.get("id")
        job = s.get(job_id)
        if job is None:
            continue
        label = " · ".join(x for x in (e.get("filename"), e.get("column")) if x) or job_id
        rows.append(html.Li(className="job-history-row", children=[
            html.A(label, href=f"/?job={job_id}", className="job-history-link"),
            html.Span(history_meta(job), className=f"job-history-meta is-{job.status}"),
        ]))
    if not rows:
        return None
    return html.Div(className="job-history", children=[
        html.H3("Recent upload searches", className="control-label",
                id="job-history-title"),
        html.Ul(rows, className="job-history-list", **{"aria-labelledby": "job-history-title"}),
    ])


# --- polling -----------------------------------------------------------------


def _signature(snap: dict[str, Any] | None) -> dict[str, Any]:
    """A snapshot without its clocks: what has to change for the card to redraw."""
    snap = dict(snap or {})
    keys = [s.get("key") for s in snap.get("stages", [])]
    for f in _CLOCK_FIELDS:
        snap.pop(f, None)
    snap["stage_keys"] = keys
    return snap


# Every job this tab can have active at once (the queue's own cap), so no
# job it is still waiting on can lose its cancel secret to a newer one.
SECRETS_KEPT = U.MAX_ACTIVE


def submitted_state(job: J.Job, hits_stamp: Any, previous: dict[str, Any] | None) -> dict[str, Any]:
    """job-store for a job this tab just submitted.

    The tab keeps the cancel secret of every job it submitted this session,
    so following a newer job never takes away the power to cancel an older
    one, should the reader go back to it from the recent list.
    """
    secrets = {**((previous or {}).get("secrets") or {}), job.id: job.cancel_secret}
    return {"id": job.id, "secret": job.cancel_secret, "origin": "submitted",
            "hits_stamp": hits_stamp,
            "secrets": dict(list(secrets.items())[-SECRETS_KEPT:])}


def next_state(state: dict[str, Any] | None, url_job: str | None, *,
               hits_stamp: Any = None, navigated: bool = False,
               ) -> tuple[dict[str, Any] | None, bool, bool]:
    """One poll: (new job-store state, whether it changed, whether to keep polling).

    The URL wins over the session: opening a link adopts that job. `hits_stamp`
    is hits-store's timestamp now; a job adopted from a link records it, so
    the hand-off gate treats a search run after the adoption exactly as one
    run after a submission. `navigated` is true on a page load or a URL
    change: whether this job's result is on screen is then asked afresh,
    rather than trusted from a flag stored before the page was reloaded.
    """
    state = dict(state or {})
    secrets = state.get("secrets") or {}
    if url_job and url_job != state.get("id"):
        state = {"id": url_job, "origin": "link", "hits_stamp": hits_stamp,
                 "secrets": secrets}
        if secrets.get(url_job):
            state["secret"] = secrets[url_job]
    elif navigated and state.get("id"):
        state.pop("handoff", None)
    job_id = state.get("id")
    if not J.valid_job_id(job_id):
        return None, False, False
    snap = U.snapshot(job_id)
    changed = _signature(snap) != _signature(state.get("snap")) or "snap" not in state
    if changed or snap.get("status") in J.ACTIVE:
        state["snap"] = snap
    keep_polling = snap.get("status") in J.ACTIVE
    return state, changed, keep_polling


def _gone(state: dict[str, Any]) -> dict[str, Any]:
    """The state of a job whose result vanished between the poll and the read."""
    return {**state, "snap": {"id": state["id"], "status": "missing"}}


def register(app) -> None:
    @app.callback(
        Output("job-store", "data"),
        Output("job-poll", "disabled"),
        Output("job-result-store", "data"),
        Input("job-poll", "n_intervals"),
        Input("url", "search"),
        State("job-store", "data"),
        State("hits-store", "modified_timestamp"),
    )
    def poll_job(_n, search, state, hits_stamp):
        """Read the job table and publish what changed. Never touches hits-store.

        A succeeded job's result is offered to the browser whenever the page
        has not yet settled whether it is on screen (`handoff` unset); the
        gate in assets/upload-jobs.js settles it, and offering twice is
        harmless because the gate is idempotent.
        """
        navigated = ctx.triggered_id in (None, "url")
        state, changed, keep_polling = next_state(
            state, job_from_search(search), hits_stamp=hits_stamp, navigated=navigated)
        if state is None:
            # Keep the session's cancel secrets even with no job on the card.
            return no_update, True, no_update
        if navigated:
            changed = True  # the hand-off question was reopened; publish that
        result = no_update
        snap = state.get("snap") or {}
        if snap.get("status") == J.SUCCEEDED and state.get("handoff") is None:
            payload = U.load_result(state["id"])
            if payload is None:
                state, changed = _gone(state), True
            else:
                result = {"id": state["id"], "payload": payload}
        if not changed:
            return no_update, not keep_polling, result
        return state, not keep_polling, result

    # The gate between a finished job and the results on screen. It runs in
    # the browser, so it reads hits-store's timestamp at the instant of
    # writing: a sample or cohort search that landed after this upload was
    # submitted is never overwritten, whatever order the responses arrived in.
    app.clientside_callback(
        ClientsideFunction(namespace="uploadJobs", function_name="handOff"),
        Output("hits-store", "data", allow_duplicate=True),
        Output("job-store", "data", allow_duplicate=True),
        Input("job-result-store", "data"),
        State("job-store", "data"),
        State("hits-store", "modified_timestamp"),
        State("hits-store", "data"),
        prevent_initial_call=True,
    )

    @app.callback(
        Output("hits-store", "data", allow_duplicate=True),
        Output("job-store", "data", allow_duplicate=True),
        Input("job-show-results", "n_clicks"),
        State("job-store", "data"),
        prevent_initial_call=True,
    )
    def show_results(n_clicks, state):
        if not n_clicks or not state or not state.get("id"):
            return no_update, no_update
        payload = U.load_result(state["id"])
        if payload is None:
            return no_update, _gone(state)
        return payload, {**state, "handoff": "done"}

    @app.callback(
        Output("search-status", "children", allow_duplicate=True),
        Input("job-store", "data"),
        prevent_initial_call=True,
    )
    def announce_result(state):
        """Say what ran, in the status line, the moment a job's result is shown."""
        snap = (state or {}).get("snap") or {}
        if state and state.get("handoff") == "done" and snap.get("status") == J.SUCCEEDED:
            return build_status_banner(snap.get("summary") or "Finished.", kind="good")
        return no_update

    @app.callback(
        Output("upload-job-panel", "children"),
        Output("results-job-strip", "children"),
        Output("results-job-strip", "style"),
        Output("upload-job-announce", "children"),
        Input("job-store", "data"),
        Input("upload-job-panel", "id"),
    )
    def draw_job(state, _mounted):
        strip, strip_style = render_strip(state)
        return render_card(state), strip, strip_style, announcement(state)

    @app.callback(
        Output("job-cancel", "disabled"),
        Output("job-poll", "disabled", allow_duplicate=True),
        Input("job-cancel", "n_clicks"),
        State("job-store", "data"),
        prevent_initial_call=True,
    )
    def cancel_job(n_clicks, state):
        if not n_clicks or not state:
            return no_update, no_update
        U.store().request_cancel(state.get("id", ""), state.get("secret", ""))
        return True, False

    @app.callback(
        Output("job-store", "data", allow_duplicate=True),
        Output("url", "search", allow_duplicate=True),
        Input("job-dismiss", "n_clicks"),
        State("url", "search"),
        State("job-store", "data"),
        prevent_initial_call=True,
    )
    def dismiss_job(n_clicks, search, state):
        if not n_clicks:
            return no_update, no_update
        # Hide the card but keep this tab's cancel secrets (`submitted_state`).
        secrets = (state or {}).get("secrets")
        return ({"secrets": secrets} if secrets else None), search_with_job(search, None)

    @app.callback(
        Output("job-history-panel", "children"),
        Output("job-history", "data", allow_duplicate=True),
        Input("job-history", "data"),
        Input("job-history-panel", "id"),
        Input("job-store", "data"),
        prevent_initial_call="initial_duplicate",
    )
    def draw_history(entries, _mounted, state):
        # Redrawn when a job changes state too, so its status word is current.
        if ctx.triggered_id == "job-store" and not _status_changed(state):
            return no_update, no_update
        live = live_history(entries)
        pruned = live if len(live) != len(entries or []) else no_update
        return render_history(live), pruned


def _status_changed(state: dict[str, Any] | None) -> bool:
    snap = (state or {}).get("snap") or {}
    # "missing" too: a job that expired while on the card must leave the
    # recent list, on screen and in storage, when the card says so.
    return snap.get("status") in (*J.FINAL, J.QUEUED, "missing")


def remember(history: list[dict[str, Any]] | None, job: J.Job) -> list[dict[str, Any]]:
    """Prepend a submitted job to this browser's recent list, newest first."""
    entry = {"id": job.id, "filename": job.params.get("filename", ""),
             "column": job.params.get("column", ""), "at": time.time()}
    rest = [e for e in live_history(history) if e.get("id") != job.id]
    return [entry, *rest][:HISTORY_LIMIT]

