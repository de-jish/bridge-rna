"""Retrieval callbacks, registered onto the shell's Dash app.

These were module-level `@app.callback` decorators against a module-level app
object, which is exactly what a router cannot mount. They are the same bodies,
one indent level deeper, inside a `register(app)` the shell calls once.
"""

from __future__ import annotations

import atexit
import base64
import contextlib
import fcntl
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

import pandas as pd
from dash import ALL, ClientsideFunction, Input, Output, State, ctx, html, no_update

from .ai import (
    _call_ai_summary,
    _format_geo_context_text,
    _format_hits_table_text,
    _format_osdr_query_text,
    _load_ai_prompt_template,
    SummaryFailure,
    unavailable_reason,
)
from . import cohorts as C
from . import digest
from . import upload_job_view, upload_jobs
from . import scoring as S
from .config import GENERIC_ENTREZ_EMAIL, MAX_UPLOAD_BYTES
from .geo import _enrich_hits_from_ncbi_eutils
from .layout import (
    QUERY_MODES,
    default_study,
    linked_study,
    samples_df,
    study_request,
)
from .panels import (
    build_cohort_card,
    build_details_panel,
    build_status_banner,
)
from .results_view import requested_match_count
from .retrieval import (
    COHORT_MODE,
    TIER_CACHED,
    TIER_SUBPROCESS,
    TIER_UNAVAILABLE,
    cached_query_vectors,
    run_cohort_retrieval_with_neighborhood,
    sample_tier,
    search_hits_with_neighborhood,
)
from .payloads import (
    _evidence_payload,
    _query_dict,
    _retrieval_phrase,
    _scoring_fields,
    _scoring_note,
)
from .util import _last_nonempty_line, _safe_str, counts_column_reason, counts_separator


# --- Cohort mode -------------------------------------------------------------


def _cohort_query_series(cohort, geometry, excluded: list[str]) -> pd.Series:
    """A query identity for a pooled cohort, standing where a sample row does.

    A cohort is not in `samples_df` and has no single sample name, so the figure
    and the inspector need an identity synthesized from the group. It carries
    `is_cohort` so the inspector renders it as a group rather than as one sample
    with a blank name, and the member lists travel as newline-joined strings
    because the store is JSON and this keeps the payload flat.

    `sample_id` is deliberately *not* a member's key. The banner and the query
    node must never label a pooled result with one animal's name.
    """
    grouped = ", ".join(C.FACETS_BY_KEY[k].label for k in cohort.facets)
    outliers = [m for m, flag in zip(geometry.members, geometry.outliers) if flag]
    return pd.Series({
        "sample_id": cohort.cohort_id,
        "sample_name": cohort.describe(),
        "cohort_label": cohort.label,
        "study_id": cohort.study,
        "tissue": cohort.tissue_label,
        "condition": cohort.values.get("spaceflight", ""),
        "is_cohort": "1",
        "grouped_by": grouped,
        "members": "\n".join(geometry.members),
        "excluded": "\n".join(excluded),
        "outliers": "\n".join(outliers),
    })


def _geometry_for(members: list[str]) -> tuple[Any, list[str]]:
    """Cohort geometry over the members that have a cached vector.

    Returns `(geometry, missing)`. A member with no cached embedding cannot be
    pooled, and silently averaging the rest would make the interface state a
    size it did not use.
    """
    rows, missing = cached_query_vectors(members)
    usable = [m for m in members if m not in set(missing)]
    if rows.shape[0] == 0:
        return None, missing
    return C.cohort_geometry(usable, rows), missing


def _cohort_options(study: str, facets: list[str]) -> list[dict[str, Any]]:
    """This study's cohorts, with size, and singletons disabled with the reason.

    Same treatment the sample picker gives an unretrievable sample: shown,
    disabled, and saying why, rather than hidden. A cohort that vanishes looks
    like a bug in the grouping; a disabled one is a fact about the study.
    """
    opts = []
    for c in C.build_cohorts(facets=facets, study=study):
        singleton = c.size < C.MIN_COHORT_SIZE
        suffix = ("  ·  1 sample, nothing to pool" if singleton
                  else f"  ·  {c.size} samples"
                       + ("  ·  low N" if c.tier == C.TIER_LOW_N else ""))
        opts.append({"label": f"{c.label}{suffix}", "value": c.cohort_id,
                     "disabled": singleton})
    return opts




def _query_series(hits_payload: dict[str, Any] | None) -> pd.Series | None:
    """Resolve the query row for a stored retrieval, uploaded or catalog.

    Prefers the `query` dict carried in the payload (the only source an uploaded
    sample has) and falls back to the OSDR catalog by `sample_id` so retrievals
    stored before this field existed still resolve.
    """
    q = (hits_payload or {}).get("query")
    if isinstance(q, dict) and q:
        return pd.Series(q)
    sid = _safe_str((hits_payload or {}).get("sample_id"))
    match = samples_df.loc[samples_df["sample_id"] == sid]
    return match.iloc[0] if not match.empty else None




# --- staging an uploaded counts file ----------------------------------------
#
# An upload has to reach disk, because the embedder is a subprocess and takes a
# path. The first version wrote a `NamedTemporaryFile(delete=False)` per upload
# and never removed any of them, so a long-lived instance accumulated one
# whole counts matrix (about 1.3 MB for a two-sample OSDR file, up to the
# 200 MB cap) per upload, forever, surviving process exit. A single looped E2E
# run left 32 files and 29 MB behind.
#
# Three bounds fix that without changing the flow: every staged file lives in
# one process-owned directory removed at exit, each session's previous file is
# unlinked when its next upload arrives, and a directory abandoned by a killed
# process is reaped by the next run. Steady state is one file per active
# session, and nothing outlives the process for longer than one restart.
_UPLOAD_DIR: Path | None = None
_UPLOAD_DIR_PREFIX = "bridge_rna_uploads_"


def _sweep_abandoned_upload_dirs() -> list[Path]:
    """Reap staging directories whose owning process is gone.

    Exit-time cleanup cannot carry this on its own. `atexit` does not run on
    SIGTERM, which is how a supervisor stops a server, nor on SIGKILL or a
    crash - and a signal handler is not an option either, because uploads
    arrive on Dash's request threads and `signal.signal` may only be called
    from the main one. So each staging directory is tagged with its owner's
    PID, and the next run reaps the ones whose owner is no longer running.

    PID reuse can only make a dead directory look alive, which delays its
    cleanup by one run; it can never remove a live server's staged file.
    """
    reaped: list[Path] = []
    for d in Path(tempfile.gettempdir()).glob(f"{_UPLOAD_DIR_PREFIX}*"):
        m = re.match(rf"{_UPLOAD_DIR_PREFIX}(\d+)_", d.name)
        if not d.is_dir() or not m:
            continue
        pid = int(m.group(1))
        # `os.kill(0, ...)` addresses the whole process group rather than a
        # process, so PID 0 must never reach the liveness probe.
        if pid <= 0 or pid == os.getpid():
            continue
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            shutil.rmtree(d, ignore_errors=True)
            reaped.append(d)
        except OSError:
            pass  # Alive but owned by another user: not ours to remove.
    return reaped


def _upload_dir() -> Path:
    """The one directory staged uploads live in, created on first use."""
    global _UPLOAD_DIR
    if _UPLOAD_DIR is None:
        _sweep_abandoned_upload_dirs()
        _UPLOAD_DIR = Path(tempfile.mkdtemp(
            prefix=f"{_UPLOAD_DIR_PREFIX}{os.getpid()}_"))
        atexit.register(shutil.rmtree, _UPLOAD_DIR, True)
    return _UPLOAD_DIR


#: How long a staged upload outlives its last use. The file is reachable only
#: through `upload-store`, which lives in the page's memory, so a reloaded or
#: closed tab can never use or discard its file again; without this, each such
#: file stayed on disk until the server process exited, which on the NASA
#: server is weeks. A search refreshes the file's clock, so a tab that keeps
#: searching one upload keeps it.
STAGED_UPLOAD_TTL_S = 6 * 3600


def _staging_dirs() -> list[Path]:
    """Every live staging directory: this process's and its sibling workers'."""
    _upload_dir()
    root = Path(tempfile.gettempdir())
    return [d for d in root.glob(f"{_UPLOAD_DIR_PREFIX}*")
            if d.is_dir() and not d.is_symlink()
            and re.match(rf"{_UPLOAD_DIR_PREFIX}\d+_", d.name)]


def _is_staged_upload(path: str) -> Path | None:
    """`path` resolved, if it names a file some worker of this app staged.

    Gunicorn runs two workers, and the upload and the search that uses it can
    land on different ones, so this accepts a file in *any* app staging
    directory - but only a regular `upload_*` file directly inside one, under
    the shared temp root. Anything else would let a crafted store reach an
    arbitrary server file.
    """
    if not path:
        return None
    try:
        given = Path(path)
        if given.is_symlink():
            return None
        p = given.resolve()
        root = Path(tempfile.gettempdir()).resolve()
    except OSError:
        return None
    if (p.is_file() and p.name.startswith("upload_") and p.parent.parent == root
            and re.match(rf"{_UPLOAD_DIR_PREFIX}\d+_", p.parent.name)):
        return p
    return None


@contextlib.contextmanager
def _staging_lock():
    """One lock across every worker for "is this staged file still in use?".

    The reaper's look-then-delete and a search's look-then-refresh each take
    it, so a file is never deleted on an age read just before a search
    restarted its clock (Codex): whichever goes first, the other sees it.
    """
    fd = os.open(os.path.join(tempfile.gettempdir(), "bridge_rna_uploads.lock"),
                 os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _reap_stale_uploads(now: float | None = None) -> list[Path]:
    """Remove staged uploads, any worker's, unused for `STAGED_UPLOAD_TTL_S`."""
    cutoff = (time.time() if now is None else now) - STAGED_UPLOAD_TTL_S
    reaped = []
    with _staging_lock():
        for f in (f for d in _staging_dirs() for f in d.glob("upload_*")):
            try:
                if f.is_file() and f.stat().st_mtime < cutoff:
                    f.unlink()
                    reaped.append(f)
            except OSError:
                pass
    return reaped


def _stage_upload(raw: bytes, suffix: str) -> str:
    _reap_stale_uploads()
    fh = tempfile.NamedTemporaryFile(
        prefix="upload_", suffix=suffix, dir=str(_upload_dir()), delete=False)
    try:
        fh.write(raw)
    finally:
        fh.close()
    return fh.name


def _upload_suffix(filename: str) -> str:
    """The suffix a staged upload keeps: `.tsv.gz` stays `.tsv.gz`, not `.gz`.

    The separator is read from the staged name, here and in the embed script, so
    dropping the inner suffix parsed a gzipped TSV with commas.
    """
    suffixes = [x.lower() for x in Path(filename).suffixes]
    if len(suffixes) >= 2 and suffixes[-1] == ".gz" and suffixes[-2] in (".csv", ".tsv", ".txt"):
        return "".join(suffixes[-2:])
    return suffixes[-1] if suffixes else ".csv"


UPLOAD_PREVIEW_ROWS = 200


def _upload_columns(path: str | Path, sep: str) -> list[str]:
    """The sample columns of a staged counts file, or ValueError with a plain reason.

    Reads the header and the first rows only, so a file of words is refused as
    it is loaded and Embed & search never becomes clickable for it. The embed
    script repeats the check over the whole chosen column with the same sentence.
    """
    try:
        head = pd.read_csv(path, sep=sep, index_col=0, nrows=UPLOAD_PREVIEW_ROWS)
    except Exception as exc:  # noqa: BLE001 - surfaced as one sentence
        raise ValueError(f"Could not read the counts file: {exc}") from exc
    if not len(head.columns):
        raise ValueError("No sample columns found. Expected mouse Ensembl gene IDs in the "
                         "first column and one or more sample columns.")
    # A text column (gene symbols beside the counts, say) is not a sample, so it
    # is left out of the picker; a file with no usable column at all is refused.
    # Fewer rows than asked for means the preview is the whole file, so an empty
    # column (the blank template) is refused here rather than after a queue.
    complete = len(head) < UPLOAD_PREVIEW_ROWS
    reasons = {str(c): counts_column_reason(str(c), head[c], complete=complete)
               for c in head.columns}
    cols = [c for c, reason in reasons.items() if not reason]
    if not cols:
        raise ValueError(next(iter(reasons.values())))
    return cols


def _discard_upload(previous: dict[str, Any] | None) -> None:
    """Remove the file a previous upload in this session staged, if any.

    Confined by `_is_staged_upload`, so a malformed or stale store cannot point
    this at anything the app did not itself write; the file may have been
    staged by the other worker.
    """
    p = _is_staged_upload(_safe_str((previous or {}).get("path")))
    if p is None:
        return
    try:
        p.unlink()
    except OSError:
        pass


def _search_stamp() -> float:
    """When a search ran, so no two searches' payloads are ever equal.

    `dcc.Store` moves `modified_timestamp` only when the data changes by deep
    equality, and an upload job's hand-off gate reads that timestamp to tell
    whether the reader searched again after submitting. Rerunning the same
    search returns the same payload, which used to leave the timestamp still
    and let a finishing upload overwrite the search the reader had just run.
    """
    return time.time()


def _staged_upload_path(store: dict[str, Any] | None) -> Path | None:
    """The staged file an upload-store names, if the app staged it.

    upload-store lives in the browser, so its path is the browser's claim;
    `_is_staged_upload` decides whether to believe it.
    """
    with _staging_lock():
        p = _is_staged_upload(_safe_str((store or {}).get("path")))
        if p is None:
            return None
        try:
            os.utime(p)  # in use: restart its clock (see STAGED_UPLOAD_TTL_S)
        except OSError:
            return None
    return p


def _format_bytes(n: int) -> str:
    size = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{n} B"


def _requested_sample(search: str | None) -> str:
    """The `q` parameter of a `/?q=<sample_id>` URL, or "".

    This is how the map hands a sample to the retrieval view. It is a URL
    parameter rather than a shared store so the link is a real link: it can be
    opened in a new tab, bookmarked, or pasted to a colleague.
    """
    if not search:
        return ""
    return _safe_str(parse_qs(search.lstrip("?")).get("q", [""])[0])


def _still_loading(study: str) -> Any:
    """Search pressed in the moment after a study change, while the picker
    below still holds the previous study's choice. Searching with that would
    answer for a study that is no longer on screen."""
    return build_status_banner(
        f"{study} was still loading. Press Search again.", kind="info")


def register(app) -> None:
    """Attach every retrieval callback to `app`. Called once by the shell."""
    from . import results_view  # noqa: PLC0415 - layout imports it too

    results_view.register(app)

    # The guided example (`bridge_rna/example.py`): once the sample dropdown holds the
    # `?q=` sample of an `&example=1` link, and the match count its `?k=`,
    # press the real Search button. Both are set by their own server
    # callbacks from the address, in either order, so the runner waits for
    # both rather than racing them. Clientside, because the press must be the
    # reader's own path through `run_search`. `assets/example.js`.
    app.clientside_callback(
        ClientsideFunction(namespace="example", function_name="runExample"),
        Output("example-store", "data"),
        Input("sample-dropdown", "value"),
        Input("topk-input", "value"),
        State("url", "search"),
    )

    @app.callback(
        Output("study-link-store", "data"),
        Input("url", "search"),
        State("study-dropdown", "value"),
        State("study-link-store", "data"),
        prevent_initial_call=True,
    )
    def read_study_link(search: str | None, shown: str | None,
                        answered: dict[str, Any] | None):
        """Read the study a `/?study=` or `/?q=` link names; the browser applies it.

        Runs when `dcc.Location` publishes the query string: on mount, which is
        how a pasted or external link takes effect, and on live navigation. An
        address that still makes the same request - an upload job adding its
        `job=` - is not a new link, so it leaves the reader's own pick alone.
        """
        request = study_request(search)
        if request == (answered or {}).get("request"):
            return no_update
        study, note = linked_study(search)
        if note:
            study = default_study  # what the note says is showing
        return {"request": request, "study": study, "note": note, "shown": shown}

    app.clientside_callback(
        ClientsideFunction(namespace="studyLink", function_name="apply"),
        Output("study-dropdown", "value"),
        Output("study-link-note", "children"),
        Input("study-link-store", "data"),
        State("study-dropdown", "value"),
        prevent_initial_call=True,
    )
    app.clientside_callback(
        ClientsideFunction(namespace="studyLink", function_name="dismiss"),
        Output("study-link-note", "children", allow_duplicate=True),
        Input("study-dropdown", "value"),
        State("study-link-store", "data"),
        State("study-link-note", "children"),
        prevent_initial_call=True,
    )

    @app.callback(
        Output("sample-dropdown", "options"),
        Output("sample-dropdown", "value"),
        Input("study-dropdown", "value"),
        State("url", "search"),
    )
    def update_sample_options(study_id: str, search: str | None = None):
        """List a study's samples, and say up front which ones can be answered.

        788 of the 2,896 samples cannot be retrieved by any path: 733 have no
        recorded spaceflight value, which the embedding filter drops before it
        looks for the sample, and 55 pass that filter but match no column in
        their counts matrix. They stay in the list and are disabled rather than
        hidden: a sample that silently vanishes looks like a bug in the
        catalogue, while a disabled one with a reason is a fact about the data.
        This is the treatment the map's color-by menu gives a field whose
        artifact is not built.
        """
        filtered = samples_df[samples_df["study_id"] == study_id].copy()
        suffix = {
            TIER_CACHED: "",
            TIER_SUBPROCESS: "  ·  slow, not on the map",
            TIER_UNAVAILABLE: "  ·  unavailable",
        }
        opts = []
        for _, r in filtered.iterrows():
            tier = sample_tier(_safe_str(r["sample_id"]), _safe_str(r["sample_name"]),
                               _safe_str(r.get("counts_path")),
                               _safe_str(r.get("condition")))
            label = (f"{_safe_str(r['sample_name'])} | {_safe_str(r['condition'])}"
                     f" | {_safe_str(r['tissue'])}{suffix[tier]}")
            opts.append({"label": label, "value": _safe_str(r["sample_id"]),
                         "disabled": tier == TIER_UNAVAILABLE})
        # Never select a disabled option. Two studies - OSD-462 (54 samples)
        # and OSD-374 (16) - have nothing selectable at all, and choosing
        # opts[0] there would arm Search with a query that cannot succeed.
        # Selecting nothing is the honest state, and the preview explains it.
        enabled = [o for o in opts if not o["disabled"]]
        # A `?q=` link from the map wins, provided that sample is in this study
        # and is actually retrievable. Otherwise the first enabled option.
        requested = _requested_sample(search)
        if requested and any(o["value"] == requested for o in enabled):
            return opts, requested
        return opts, (enabled[0]["value"] if enabled else None)


    @app.callback(
        Output("sample-preview", "children"),
        Input("sample-dropdown", "value"),
        State("study-dropdown", "value"),
    )
    def update_sample_preview(sample_id: str, study_id: str | None = None):
        """Instant local summary of the selected OSDR sample, shown before any search."""
        empty = html.P("Select a sample to preview its metadata.", className="sample-preview-empty")
        if not sample_id:
            # No sample is selected. Usually that just means the page just
            # loaded - but for the 24 studies where every sample is
            # unavailable, the picker deliberately selects nothing, and a
            # generic "select a sample" hides why nothing is selectable. Say so.
            if study_id is not None:
                in_study = samples_df[samples_df["study_id"] == study_id]
                if len(in_study) and all(
                    sample_tier(_safe_str(r["sample_id"]), _safe_str(r["sample_name"]),
                                _safe_str(r.get("counts_path")), _safe_str(r.get("condition")))
                    == TIER_UNAVAILABLE
                    for _, r in in_study.iterrows()
                ):
                    return html.P(
                        f"No sample in {study_id} can be retrieved: none has a "
                        "spaceflight condition recorded, or the counts matrix "
                        "does not contain it. Choose another study.",
                        className="sample-preview-empty")
            return empty
        # Belt and braces: the picker never selects a disabled option, but if a
        # sample reaches here that cannot be answered, say so before the click
        # rather than after a wait.
        match_any = samples_df.loc[samples_df["sample_id"].astype(str) == str(sample_id)]
        if not match_any.empty:
            r0 = match_any.iloc[0]
            if sample_tier(_safe_str(r0["sample_id"]), _safe_str(r0["sample_name"]),
                           _safe_str(r0.get("counts_path")),
                           _safe_str(r0.get("condition"))) == TIER_UNAVAILABLE:
                reason = ("no spaceflight condition is recorded for it"
                          if not _safe_str(r0.get("condition"))
                          else "its name matches no column in its study's counts matrix")
                return html.P(
                    f"This sample cannot be retrieved: {reason}, so there is "
                    "nothing to embed.",
                    className="sample-preview-empty")
        match = samples_df.loc[samples_df["sample_id"].astype(str) == str(sample_id)]
        if match.empty:
            return empty
        row = match.iloc[0]

        def _tidy(value: Any) -> str:
            # Unwrap ISA-Tab unit annotations, e.g. "37 {day}" -> "37 day".
            return re.sub(r"\s*\{([^}]*)\}", r" \1", _safe_str(value)).strip()

        fields = [
            ("Study", _tidy(row.get("study_id"))),
            ("Tissue", _tidy(row.get("tissue"))),
            ("Spaceflight", _tidy(row.get("condition"))),
            ("Strain", _tidy(row.get("strain"))),
            ("Sex", _tidy(row.get("sex"))),
            ("Duration", _tidy(row.get("duration"))),
        ]
        detail_rows = [
            html.Div(
                className="sample-preview-row",
                children=[
                    html.Span(label, className="sample-preview-key"),
                    html.Span(value, className="sample-preview-val"),
                ],
            )
            for label, value in fields
            if value
        ]
        return html.Div(
            className="sample-preview-card",
            children=[
                html.Div(_safe_str(row.get("sample_name")), className="sample-preview-name"),
                html.Div(className="sample-preview-grid", children=detail_rows),
            ],
        )


    @app.callback(
        Output("hits-store", "data"),
        Output("search-status", "children"),
        Input("search-button", "n_clicks"),
        State("sample-dropdown", "value"),
        State("topk-input", "value"),
        State("topk-slider", "value"),
        State("entrez-email-input", "value"),
        State("biopython-toggle", "value"),
        State("matching", "value"),
        State("study-dropdown", "value"),
        running=[
            (Output("search-button", "disabled"), True, False),
            (Output("query-running-indicator", "children"), "Finding related ARCHS4 samples...", ""),
        ],
    )
    def run_search(
        n_clicks: int,
        sample_id: str,
        topk: int,
        topk_position: float,
        entrez_email: str | None,
        biopython_toggle: list[str] | None,
        matching: str | None = None,
        study: str | None = None,
    ):
        # Only a click searches. This callback also fires when the view mounts,
        # and it used to answer that call with `None` - which wiped the
        # session's hits-store every time someone came back from the map, so
        # the retrieval the map had just drawn was gone from the view that ran
        # it. The cohort and upload callbacks already guard the same way.
        if not n_clicks:
            return no_update, no_update
        if not sample_id:
            return None, None

        q_row = samples_df.loc[samples_df["sample_id"] == sample_id].iloc[0]
        if study and _safe_str(q_row["study_id"]) != study:
            return no_update, _still_loading(study)
        enable_biopython = bool(biopython_toggle and "on" in biopython_toggle)
        email_value = _safe_str(entrez_email) or GENERIC_ENTREZ_EMAIL
        scoring = S.resolve(matching)
        try:
            hits_df, neighborhood_df, mode, profile = search_hits_with_neighborhood(
                samples_df=samples_df,
                sample_id=sample_id,
                topk=requested_match_count(topk, topk_position),
                entrez_email=email_value,
                enable_biopython_metadata=enable_biopython,
                scoring=scoring,
            )
        except Exception as exc:
            detail = getattr(exc, "detail", "") or _safe_str(exc)
            return (
                None,
                build_status_banner(
                    _last_nonempty_line(_safe_str(exc)) or "Retrieval failed.",
                    kind="error",
                    detail=detail,
                ),
            )

        # Name the path that actually ran. This used to special-case only
        # "precomputed", so when the cached path was added every one of its
        # results was announced as "real demo script output" - the interface
        # asserting something that was not true about how the answer was made.
        how = _retrieval_phrase(mode)
        # The precomputed path (a supplied query-embedding table) does not
        # enrich even when the box is ticked, so it must not claim to. Only the
        # cached and demo paths run the NCBI fetch.
        enriched = (enable_biopython and _safe_str(entrez_email)
                    and mode in ("cached", "demo"))
        # Only the cached path scans with the precomputed vector; the supplied
        # table and the subprocess return cosine rankings, and say so.
        effective = scoring if mode == "cached" else S.COSINE
        status_message = (
            f"Retrieved {len(hits_df):,} hits {how}"
            + (", plus GEO and PubMed enrichment." if enriched else ".")
            + _scoring_note(scoring, effective)
        )
        status = build_status_banner(status_message, kind="good")
        payload = {
            **_scoring_fields(effective),
            "sample_id": sample_id,
            "entrez_email": email_value,
            "biopython_enabled": bool(enable_biopython),
            "mode": mode,
            "hits": hits_df.to_dict(orient="records"),
            "score_profile": profile,
            "query": _query_dict(q_row),
            "neighborhood": _evidence_payload(
                neighborhood_df, label=_safe_str(q_row.get("sample_name")),
                mode=mode,
            ),
            "searched_at": _search_stamp(),
        }
        return payload, status


    # --- Cohort mode ------------------------------------------------------

    @app.callback(
        Output("query-mode-store", "data"),
        *[Output(f"mode-tab-{m['key']}", "className") for m in QUERY_MODES],
        *[Output(f"mode-tab-{m['key']}", "aria-selected") for m in QUERY_MODES],
        *[Output(f"mode-panel-{m['key']}", "style") for m in QUERY_MODES],
        *[Output(f"action-slot-{m['key']}", "style") for m in QUERY_MODES],
        Output("study-group", "style"),
        *[Input(f"mode-tab-{m['key']}", "n_clicks") for m in QUERY_MODES],
        # Which mode we are already in, so a call this callback did not ask for
        # can restate it instead of guessing. See the fallback below.
        State("query-mode-store", "data"),
        # The layout already renders Sample selected and the other two hidden,
        # so there is nothing for the initial call to do - and doing it anyway
        # was a real bug rather than a wasted round trip. Restyling the action
        # slots on load remounted the buttons inside them, and a Dash callback
        # fires when an input component newly appears, so both the cohort and
        # the upload search callbacks ran at page load with `n_clicks: 0`.
        # The canvas greeted every visitor with "Cohort retrieval failed".
        prevent_initial_call=True,
    )
    def switch_query_mode(*args):
        """Show one query source at a time, and only that one.

        The rail used to stack the sample picker and the upload dropzone, which
        left the reader to work out which one the Search button was armed with.
        Only one query can run, so only one source is on screen, and the button
        that runs it is the only button in the action slot.

        Everything is derived from `QUERY_MODES` rather than hand-listed, so a
        fifth source is one entry there and no edits here.
        """
        stored_mode = args[-1]
        triggered = _safe_str(ctx.triggered_id)
        active = next((m["key"] for m in QUERY_MODES
                       if f"mode-tab-{m['key']}" == triggered), "")

        if not active:
            # Not a tab click, so this is a call nobody asked for - Dash fires a
            # callback when an input component newly appears, which is the same
            # mechanism that once ran both searches at `n_clicks: 0`.
            #
            # Restate the mode we are already in. Falling back to QUERY_MODES[0]
            # would silently drop the rail back to Sample, which is a guess
            # dressed as a decision: this callback has no evidence the user
            # wants Sample, only that something remounted a tab.
            #
            # This is belt and braces rather than the fix for anything observed:
            # the bug that *looked* like this - clicking Cohort on arrival and
            # watching the panel close itself - was the router repainting the
            # whole view on top of a correct answer, and it is fixed in
            # `app.render_page`.
            keys = {m["key"] for m in QUERY_MODES}
            candidate = _safe_str(stored_mode)
            active = candidate if candidate in keys else QUERY_MODES[0]["key"]
        shown, hidden = {}, {"display": "none"}

        # The empty plot invites what the active mode can do. That now follows
        # from `query-mode-store` in results_view.update_plot, which never
        # replaces a drawn result - switching modes to look at the controls must
        # not throw one away.

        return (
            active,
            *["mode-tab" + (" is-active" if m["key"] == active else "")
              for m in QUERY_MODES],
            *["true" if m["key"] == active else "false" for m in QUERY_MODES],
            *[shown if m["key"] == active else hidden for m in QUERY_MODES],
            *[shown if m["key"] == active else hidden for m in QUERY_MODES],
            # Upload has no study; Sample and Cohort share one.
            hidden if active == "upload" else shown,
        )

    @app.callback(
        Output("cohort-facets-store", "data"),
        Output({"type": "facet-chip", "key": ALL}, "className"),
        Output({"type": "facet-chip", "key": ALL}, "aria-pressed"),
        Input({"type": "facet-chip", "key": ALL}, "n_clicks"),
        State("cohort-facets-store", "data"),
    )
    def toggle_facet(_clicks, current: list[str] | None):
        """Add or remove one facet from the cohort definition.

        `normalize_facets` is what actually decides the set, so the pinned study
        cannot be removed even by a crafted request, and the order is always the
        registry's rather than click order.
        """
        chosen = set(C.normalize_facets(current))
        clicked = ctx.triggered_id
        if isinstance(clicked, dict) and clicked.get("type") == "facet-chip":
            key = clicked.get("key")
            if key in C.FACETS_BY_KEY and key not in C.PINNED_FACETS:
                chosen.symmetric_difference_update({key})
        active = C.normalize_facets(chosen)
        return (
            list(active),
            ["facet-chip" + (" is-on" if f.key in active else "")
             + (" is-pinned" if f.pinned else "") for f in C.CHIP_FACETS],
            ["true" if f.key in active else "false" for f in C.CHIP_FACETS],
        )

    @app.callback(
        Output("cohort-facet-summary", "children"),
        Input("cohort-facets-store", "data"),
    )
    def describe_cohort_definition(facets: list[str] | None):
        """What the current definition produces, over the whole corpus.

        Corpus-wide rather than per-study on purpose: this line reports the
        consequence of the *definition*, and a definition is not a property of
        whichever study happens to be selected. The per-study consequence is
        already visible in the cohort dropdown right below it.
        """
        if not C.cohorts_available():
            return html.Span(
                "Cohorts need cache/osdr_metadata.parquet. Run "
                "precompute/embed_osdr.py.", className="facet-summary-warn")
        groups = [c for c in C.build_cohorts(facets=facets)]
        poolable = [c for c in groups if c.size >= C.MIN_COHORT_SIZE]
        if not poolable:
            return html.Span("This definition produces no cohort with two or "
                             "more samples.", className="facet-summary-warn")
        sizes = [c.size for c in poolable]
        pooled = sum(sizes)
        return [
            html.Strong(f"{len(poolable)} cohorts"),
            f" across {len({c.study for c in poolable})} studies · "
            f"{min(sizes)} to {max(sizes)} samples each · "
            f"{pooled:,} of {len(C.cohort_metadata()):,} samples grouped",
        ]

    @app.callback(
        Output("cohort-dropdown", "options"),
        Output("cohort-dropdown", "value"),
        Input("study-dropdown", "value"),
        Input("cohort-facets-store", "data"),
        State("cohort-dropdown", "value"),
    )
    def update_cohort_options(study: str, facets: list[str] | None,
                              current: str | None):
        """List this study's cohorts, keeping the selection where it survives.

        Reticking a facet redefines every cohort, so most selections cannot
        survive it. The one that can is an unchanged id, and holding onto it
        means widening from tissue+arm to arm alone does not throw away the
        cohort you were looking at when it happens to be the same group.
        """
        opts = _cohort_options(_safe_str(study), facets or list(C.DEFAULT_FACETS))
        enabled = [o for o in opts if not o["disabled"]]
        if current and any(o["value"] == current for o in enabled):
            return opts, current
        return opts, (enabled[0]["value"] if enabled else None)

    @app.callback(
        Output("cohort-members", "options"),
        Output("cohort-members", "value"),
        Input("cohort-dropdown", "value"),
        State("cohort-facets-store", "data"),
    )
    def update_cohort_members(cohort_id: str | None, facets: list[str] | None):
        """List the cohort's members, every one of them ticked to begin with.

        Each row carries its leave-one-out cosine: the member's agreement with
        the centroid of *the others*, which is the statistic that can actually
        surface an outlier. Scoring against the full centroid would let an
        outlier drag the reference towards itself and hide inside it.
        """
        cohort = C.find_cohort(_safe_str(cohort_id), facets=facets)
        if cohort is None:
            return [], []
        geometry, _missing = _geometry_for(list(cohort.members))
        if geometry is None:
            return [], []
        options = []
        for name, loo, is_outlier in zip(geometry.members, geometry.loo_cosines,
                                         geometry.outliers):
            short = name.split("|", 1)[-1]
            tag = "  ·  furthest from the rest" if is_outlier else ""
            options.append({
                "label": f"{short}  ·  {loo:.4f}{tag}",
                "value": name,
            })
        return options, list(geometry.members)

    @app.callback(
        Output("cohort-card", "children"),
        Output("cohort-compare-card", "children"),
        Output("cohort-members-summary", "children"),
        Output("cohort-search-button", "disabled"),
        Input("cohort-members", "value"),
        Input("cohort-dropdown", "value"),
        Input("cohort-compare-dropdown", "value"),
        State("cohort-facets-store", "data"),
    )
    def update_cohort_card(included: list[str] | None, cohort_id: str | None,
                           compare_id: str | None, facets: list[str] | None):
        """Restate the pooled size of every query that is about to run.

        It reads the *included* members rather than the cohort's full
        membership, because excluding two of six changes the size the card
        states. A card that kept quoting the cohort's nominal size while the
        pool shrank underneath it would be the same failure as the status banner
        that announced cached results as subprocess output.

        The same argument reaches one step further and is why this writes two
        cards. Arming a comparison runs a *second* independent pooled query, and
        the rail used to say nothing about its size at all while both the
        network figure and the map gave it a color and drew it. A pooled query
        that is described nowhere is one the reader cannot weigh: cohort B can
        easily be the smaller and shakier of the two, which is exactly what
        decides how much of the overlap number to believe.

        B's membership is not editable - the member ticks belong to the
        selected cohort - so its card always describes the whole sibling.
        """
        empty = ""
        cohort = C.find_cohort(_safe_str(cohort_id), facets=facets)
        if cohort is None:
            # It promised the trust readout this card used to carry. Nothing
            # here can deliver that any more, and in the only state that shows
            # this line the study has no poolable cohort to select either.
            return (html.Div("No cohort in this study has two or more samples "
                             "to pool.",
                             className="cohort-card cohort-card--empty"),
                    empty, "Members", True)
        members = [m for m in (included or []) if m in set(cohort.members)]
        excluded = [m for m in cohort.members if m not in set(members)]

        # The second card is resolved first so it can be reported even while the
        # first is in a state that cannot pool. Its absence is the common case
        # and costs one dict lookup.
        other = C.find_cohort(_safe_str(compare_id), facets=facets)
        other_card, role = empty, ""
        if other is not None:
            other_geometry, _ = _geometry_for(list(other.members))
            if other_geometry is not None:
                facet = C.contrast_facet(cohort, other)
                contrast = (C.FACETS_BY_KEY[facet].label.lower()
                            if facet else "")
                role = "a"
                other_card = build_cohort_card(other, other_geometry, role="b",
                                               contrast=contrast)

        if len(members) < C.MIN_COHORT_SIZE:
            note = ("Tick at least two samples to pool."
                    if excluded else
                    "Pooling needs at least two samples.")
            return (html.Div(note, className="cohort-card cohort-card--empty"),
                    other_card, f"Members ({len(members)} of {cohort.size})",
                    True)
        geometry, _missing = _geometry_for(members)
        if geometry is None:
            return (html.Div("These samples have no precomputed embeddings.",
                             className="cohort-card cohort-card--empty"),
                    other_card, "Members", True)
        summary = (f"Members ({len(members)})" if not excluded
                   else f"Members ({len(members)} of {cohort.size}, "
                        f"{len(excluded)} excluded)")
        return (build_cohort_card(cohort, geometry, role=role), other_card,
                summary, False)

    @app.callback(
        Output("cohort-compare-dropdown", "options"),
        Output("cohort-compare-dropdown", "value"),
        Output("cohort-compare-hint", "children"),
        Input("cohort-dropdown", "value"),
        State("cohort-facets-store", "data"),
    )
    def update_compare_options(cohort_id: str | None, facets: list[str] | None):
        """Offer only siblings that differ in exactly one facet.

        That restriction is what makes the comparison mean anything. Two cohorts
        differing only in the spaceflight arm produce an overlap number that is
        about the arm; two differing in tissue *and* arm produce a number nobody
        can attribute to either.
        """
        cohort = C.find_cohort(_safe_str(cohort_id), facets=facets)
        if cohort is None:
            return [], None, ""
        siblings = C.sibling_cohorts(cohort)
        if not siblings:
            return ([], None,
                    "No sibling cohort in this study differs by exactly one "
                    "facet, so there is nothing to compare against.")
        opts = []
        for s in siblings:
            facet = C.contrast_facet(cohort, s)
            label = C.FACETS_BY_KEY[facet].label if facet else "differs"
            opts.append({"label": f"{s.label}  ·  {s.size} samples  ·  differs "
                                  f"by {label.lower()}",
                         "value": s.cohort_id})
        return (opts, None,
                "Runs the second cohort as its own pooled query and reports how "
                "much of the top-k the two share.")

    @app.callback(
        Output("hits-store", "data", allow_duplicate=True),
        Output("search-status", "children", allow_duplicate=True),
        Input("cohort-search-button", "n_clicks"),
        State("cohort-dropdown", "value"),
        State("cohort-members", "value"),
        State("cohort-compare-dropdown", "value"),
        State("cohort-facets-store", "data"),
        State("topk-input", "value"),
        State("topk-slider", "value"),
        State("entrez-email-input", "value"),
        State("biopython-toggle", "value"),
        State("matching", "value"),
        State("study-dropdown", "value"),
        running=[
            (Output("cohort-search-button", "disabled"), True, False),
            (Output("cohort-running-indicator", "children"),
             "Pooling the cohort and retrieving neighbors...", ""),
        ],
        prevent_initial_call=True,
    )
    def run_cohort_search(
        n_clicks: int,
        cohort_id: str | None,
        included: list[str] | None,
        compare_id: str | None,
        facets: list[str] | None,
        topk: int,
        topk_position: float,
        entrez_email: str | None,
        biopython_toggle: list[str] | None,
        matching: str | None = None,
        study: str | None = None,
    ):
        # Belt and braces against the remount case above: a search runs when
        # somebody clicks Search, and a click means n_clicks is at least one.
        if not n_clicks:
            return no_update, no_update

        cohort = C.find_cohort(_safe_str(cohort_id), facets=facets)
        if cohort is None:
            return (no_update,
                    build_status_banner("Select a cohort to start.", kind="info"))
        if study and cohort.study != study:
            return no_update, _still_loading(study)

        members = [m for m in (included or []) if m in set(cohort.members)]
        excluded = [m for m in cohort.members if m not in set(members)]
        enable_biopython = bool(biopython_toggle and "on" in biopython_toggle)
        email_value = _safe_str(entrez_email) or GENERIC_ENTREZ_EMAIL
        scoring = S.resolve(matching)

        try:
            hits_df, neighborhood_df, rows, profile = (
                run_cohort_retrieval_with_neighborhood(
                    members, topk=requested_match_count(topk, topk_position),
                    scoring=scoring)
            )
            geometry = C.cohort_geometry(members, rows)
            if enable_biopython and _safe_str(entrez_email):
                hits_df = _enrich_hits_from_ncbi_eutils(hits_df, email_value)

            other = C.find_cohort(_safe_str(compare_id), facets=facets)
            other_hits, other_neighborhood, other_geometry = (
                None, None, None
            )
            other_profile: list[float] = []
            if other is not None:
                other_hits, other_neighborhood, other_rows, other_profile = (
                    run_cohort_retrieval_with_neighborhood(
                        list(other.members), topk=requested_match_count(topk, topk_position),
                        scoring=scoring)
                )
                other_geometry = C.cohort_geometry(list(other.members), other_rows)
        except Exception as exc:
            detail = getattr(exc, "detail", "") or _safe_str(exc)
            # Cleared rather than left alone: the previous query's matches
            # under a failure banner would read as this query's answer.
            return (
                None,
                build_status_banner(
                    _last_nonempty_line(_safe_str(exc)) or "Cohort retrieval failed.",
                    kind="error", detail=detail),
            )

        query = _cohort_query_series(cohort, geometry, excluded)
        payload: dict[str, Any] = {
            **_scoring_fields(scoring),
            "sample_id": cohort.cohort_id,
            "entrez_email": email_value,
            "biopython_enabled": bool(enable_biopython),
            "mode": COHORT_MODE,
            "hits": hits_df.to_dict(orient="records"),
            "score_profile": profile,
            "query": _query_dict(query),
            # The map draws every pooled member rather than one query point,
            # because a cohort has no single position in the space.
            "member_ids": list(geometry.members),
            "neighborhood": _evidence_payload(
                neighborhood_df, label=cohort.label
            ),
        }

        how = _retrieval_phrase(COHORT_MODE)
        enriched = bool(enable_biopython and _safe_str(entrez_email))
        excluded_note = (f" {len(excluded)} excluded." if excluded else "")

        if other_hits is None:
            message = (
                f"Retrieved {len(hits_df):,} hits for {geometry.size} pooled "
                f"samples ({cohort.describe()}) {how}."
                + excluded_note
                + (" Plus GEO and PubMed enrichment." if enriched else "")
                + _scoring_note(scoring, scoring)
            )
            payload["searched_at"] = _search_stamp()
            return payload, build_status_banner(message, kind="good")

        # Two cohorts, two independent pooled queries, one network.
        other_query = _cohort_query_series(other, other_geometry, [])
        shared = set(hits_df["gsm"]) & set(other_hits["gsm"])
        union = set(hits_df["gsm"]) | set(other_hits["gsm"])
        overlap = len(shared) / len(union) if union else 0.0
        facet = C.contrast_facet(cohort, other)
        facet_label = C.FACETS_BY_KEY[facet].label.lower() if facet else "one facet"

        payload["comparison"] = {
            "query_b": _query_dict(other_query),
            "hits_b": other_hits.to_dict(orient="records"),
            "score_profile_b": other_profile,
            "shared": sorted(shared),
            "overlap": overlap,
            "facet": facet_label,
            # The map draws the second cohort's members too, for the same reason
            # it draws the first cohort's: a pooled query has no position, so
            # what can be drawn is who went into it. This is a real list rather
            # than the newline-joined `members` string inside `query_b`, which
            # exists for the inspector to print.
            "member_ids": list(other_geometry.members),
            "neighborhood_b": _evidence_payload(
                other_neighborhood, label=other.label
            ),
        }
        message = (
            f"Two pooled queries differing by {facet_label}: "
            f"{cohort.label} ({geometry.size} samples) and {other.label} "
            f"({other_geometry.size}). They share {len(shared)} of "
            f"{len(union)} retrieved samples, a Jaccard overlap of "
            f"{overlap:.2f}." + excluded_note
        )
        payload["searched_at"] = _search_stamp()
        return payload, build_status_banner(message, kind="good")

    @app.callback(
        Output("upload-store", "data"),
        Output("upload-preview", "children"),
        Output("upload-sample-column", "options"),
        Output("upload-sample-column", "value"),
        Output("upload-column-control", "style"),
        Output("upload-search-button", "disabled"),
        Input("upload-counts", "contents"),
        State("upload-counts", "filename"),
        State("upload-store", "data"),
        prevent_initial_call=True,
    )
    def handle_upload(contents: str | None, filename: str | None,
                      previous: dict[str, Any] | None = None):
        """Decode an uploaded counts file, stage it, and expose its sample columns.

        The file is decoded once, written under `_upload_dir()`, and only its
        *header* is read here so the column picker fills without parsing the
        whole matrix. The embedding itself happens later, on the Embed & search
        click, which is why the file has to persist past this callback rather
        than living in a `with` block.

        A new upload supersedes this session's previous one, so that one is
        removed first, and a file that fails to parse is removed rather than
        left behind for a search that can never use it.
        """
        hidden = {"display": "none"}
        if not contents:
            return None, "", [], None, hidden, True

        _discard_upload(previous)

        try:
            _, b64 = contents.split(",", 1)
            raw = base64.b64decode(b64)
        except Exception:
            return (None, build_status_banner("Could not decode the uploaded file.", kind="error"),
                    [], None, hidden, True)

        if len(raw) > MAX_UPLOAD_BYTES:
            msg = (f"That file is {_format_bytes(len(raw))}; the limit is "
                   f"{_format_bytes(MAX_UPLOAD_BYTES)}.")
            return None, build_status_banner(msg, kind="error"), [], None, hidden, True

        name = _safe_str(filename) or "uploaded_counts.csv"
        staged = _stage_upload(raw, _upload_suffix(name))

        def _reject(message: str):
            """Report the reason and take the unusable file back off disk."""
            _discard_upload({"path": staged})
            return (None, build_status_banner(message, kind="error"),
                    [], None, hidden, True)

        try:
            cols = _upload_columns(staged, counts_separator(staged))
        except ValueError as exc:
            return _reject(str(exc))

        options = [{"label": c, "value": c} for c in cols]
        preview = html.Div(className="upload-loaded", children=[
            html.Div(name, className="upload-filename"),
            html.Div(
                f"{len(cols)} sample column{'s' if len(cols) != 1 else ''} detected.",
                className="upload-meta"),
        ])
        store = {"path": staged, "filename": name, "columns": cols}
        # Show the column picker only when there is a choice to make.
        col_style = {} if len(cols) > 1 else hidden
        return store, preview, options, cols[0], col_style, False

    @app.callback(
        Output("job-store", "data", allow_duplicate=True),
        Output("job-history", "data"),
        Output("url", "search", allow_duplicate=True),
        Output("job-poll", "disabled", allow_duplicate=True),
        Output("search-status", "children", allow_duplicate=True),
        Input("upload-search-button", "n_clicks"),
        State("upload-store", "data"),
        State("upload-sample-column", "value"),
        State("topk-input", "value"),
        State("topk-slider", "value"),
        State("entrez-email-input", "value"),
        State("biopython-toggle", "value"),
        State("matching", "value"),
        State("job-history", "data"),
        State("hits-store", "modified_timestamp"),
        State("url", "search"),
        State("job-store", "data"),
        running=[
            (Output("upload-search-button", "disabled"), True, False),
            (Output("upload-running-indicator", "children"), "Saving the upload...", ""),
        ],
        prevent_initial_call=True,
    )
    def submit_uploaded_search(
        n_clicks: int,
        upload_store: dict[str, Any] | None,
        sample_column: str | None,
        topk: int,
        topk_position: float,
        entrez_email: str | None,
        biopython_toggle: list[str] | None,
        matching: str | None,
        history: list[dict[str, Any]] | None,
        hits_stamp: int | None,
        search: str | None,
        followed: dict[str, Any] | None,
    ):
        """Queue the uploaded sample as a job and hand the page its link.

        The embed takes tens of seconds, far longer than a request should hold
        a worker, and a reader who closes the tab should not lose it. So this
        only copies the staged file into the job's own directory and returns;
        the consumer process does the work, and `upload_job_view` follows it.
        """
        # See run_cohort_search: this one was firing at page load too, and
        # announcing "Upload a counts file first" before anyone had done
        # anything at all.
        if not n_clicks:
            return (no_update,) * 5

        staged = _staged_upload_path(upload_store)
        if staged is None:
            return (no_update,) * 4 + (build_status_banner(
                "Upload a counts file first.", kind="info"),)

        columns = (upload_store or {}).get("columns") or [""]
        column = _safe_str(sample_column) or _safe_str(columns[0])
        enable_biopython = bool(biopython_toggle and "on" in biopython_toggle)
        try:
            job = upload_jobs.submit(
                staged,
                filename=_safe_str(upload_store.get("filename")) or "uploaded file",
                column=column,
                topk=requested_match_count(topk, topk_position),
                scoring=S.resolve(matching),
                enrich=enable_biopython,
                entrez_email=_safe_str(entrez_email) or GENERIC_ENTREZ_EMAIL,
                reuse_from=(followed or {}).get("secrets"),
            )
        except upload_jobs.SubmitError as exc:
            return (no_update,) * 4 + (build_status_banner(str(exc), kind="error"),)

        state = upload_job_view.submitted_state(job, hits_stamp, followed)
        return (state, upload_job_view.remember(history, job),
                upload_job_view.search_with_job(search, job.id), False, None)

    upload_job_view.register(app)

    # The browser assembles the request (the first AI_SUMMARY_MAX_ROWS visible
    # matches' full GEO records, picked out of hits-store), so this callback can
    # own both generating and clearing - Dash discards an in-flight response
    # once a newer invocation is scheduled - without every filter change
    # posting the 385 KB payload just to clear a paragraph.
    app.clientside_callback(
        ClientsideFunction(namespace="results", function_name="aiRequest"),
        Output("ai-request-store", "data"),
        Input("ai-summary-button", "n_clicks"),
        State("results-visible-store", "data"),
        State("hits-store", "data"),
        prevent_initial_call=True,
    )

    @app.callback(
        Output("ai-summary-output", "children"),
        Output("ai-summary-status", "children"),
        Input("ai-request-store", "data"),
        Input("hits-store", "modified_timestamp"),
        Input("results-visible-store", "data"),
        running=[
            (Output("ai-summary-button", "disabled"), True, False),
            (Output("ai-summary-status", "className"), "ai-status ai-status--loading", "ai-status"),
        ],
        prevent_initial_call=True,
    )
    def generate_ai_summary(request: dict[str, Any] | None, _stamp, _visible):
        # A new result, a filter or a sort changes what a summary would be of.
        if ctx.triggered_id != "ai-request-store":
            return "", ""
        if not request or not request.get("query"):
            return "", "Run a search before generating a summary."
        if not request.get("hits"):
            return "", "No matches pass the current filters."

        query_row = _query_series(request)
        if query_row is None:
            return "", "Selected query sample is missing from local metadata."

        # Before the expensive part, not after it. Assembling the prompt fetches
        # a study abstract per accession over the network, so a machine with no
        # model installed - which is what a fresh clone is - used to spend up to
        # a minute gathering text for a request that could never be sent, and
        # only then say "install Ollama". That answer is knowable immediately.
        blocked = unavailable_reason()
        if blocked:
            return blocked, ""

        hits_df = pd.DataFrame(request.get("hits", []))
        if _safe_str(request.get("scoring")) == S.WHITENED and "score" in hits_df:
            hits_df = hits_df.rename(columns={"score": "whitened_score"})
        elif "cosine" in hits_df:
            hits_df = hits_df.drop(columns=["cosine"])   # the same number as score
        email = _safe_str(request.get("entrez_email")) or GENERIC_ENTREZ_EMAIL

        # The study abstracts and overall-design text are the substance of what
        # the model reasons over, and the local cache does not carry them. They
        # are fetched here, once, for only the matches about to be summarized:
        # before the cap moved into the request, every hit was fetched and the
        # prompt then kept 20, which at k=1,000 was a thousand round trips.
        if not hits_df.empty and "geo_summary" in hits_df.columns:
            if not hits_df["geo_summary"].astype(str).str.strip().any():
                try:
                    hits_df = _enrich_hits_from_ncbi_eutils(hits_df, email)
                except Exception as exc:  # never let enrichment block the summary
                    print(f"[ai] GEO enrichment failed, summarizing without it: {exc}",
                          flush=True)

        prompt_template = _load_ai_prompt_template()
        prompt = prompt_template.format(
            osdr_metadata=_format_osdr_query_text(query_row),
            retrieved_hits_table=_format_hits_table_text(hits_df),
            geo_summaries=_format_geo_context_text(hits_df),
            # Counted by the results view's own rules, over the matches being
            # summarized (the first rows in view, not every retrieved match).
            shared_terms=digest.prompt_text(digest.shared_terms(
                hits_df.to_dict(orient="records"), digest.load_term_table())),
        )

        summary = _call_ai_summary(prompt)
        # An error or a setup instruction is shown as it is, with no status
        # beside it: "Summary of the 8 matches shown" next to "no models are
        # installed" claimed a summary that was never produced.
        if isinstance(summary, SummaryFailure):
            return summary, ""
        total = int(request.get("total") or len(hits_df))
        scope = (f"Summary of the first {len(hits_df):,} of {total:,} matches shown."
                 if total > len(hits_df) else
                 f"Summary of the {len(hits_df):,} matches shown.")
        return summary, scope

    @app.callback(
        Output("details-panel", "children"),
        Input("inspector-store", "data"),
    )
    def render_details(context: dict[str, Any] | None):
        """The inspector, from the small context the browser picked out.

        `inspector-store` carries the query record(s), the selection and only
        the hit rows that selection needs (one GSM, or one series' rows), so a
        row click no longer posts the whole retrieval back here.
        """
        if not context:
            return [
                html.H2("Details", className="panel-title"),
                html.P("Select a match in the table or a mark in the plot to "
                       "inspect its metadata.",
                       className="details-empty"),
            ]

        entrez_email = _safe_str(context.get("entrez_email")) or GENERIC_ENTREZ_EMAIL
        selected_node = context.get("selected") or None
        q_row = _query_series(context)
        if q_row is None:
            q_row = pd.Series({"sample_id": _safe_str(context.get("sample_id"))})
        q_row_b = (pd.Series(context["query_b"])
                   if isinstance(context.get("query_b"), dict) else None)
        hits_df = pd.DataFrame(context.get("rows") or [])

        # Open a GSM whose study context was never fetched, and fetch it now -
        # one accession, for the hit actually being read. This is what makes
        # search-time enrichment safe to leave off.
        #
        # The condition tests the *study context* fields specifically. The
        # cached path always fills gse and title from the local join, so a test
        # on those would pass for every hit and the abstract would never be
        # fetched at all.
        if (selected_node and _safe_str(selected_node.get("kind")) == "gsm"
                and not hits_df.empty and entrez_email):
            gsm = _safe_str(selected_node.get("node_id"))
            one = hits_df[hits_df["gsm"] == gsm]
            if not one.empty:
                r = one.iloc[0]
                has_context = any(
                    _safe_str(r.get(c))
                    for c in ["geo_summary", "geo_design", "pubmed_ids"]
                )
                if not has_context:
                    enriched_one = _enrich_hits_from_ncbi_eutils(one.copy(), entrez_email)
                    row_mask = hits_df["gsm"] == gsm
                    for col in enriched_one.columns:
                        # Add the column first if the cached path never created
                        # it, or the fetched `_biopython` fields - platform,
                        # entry type, release date, the Publication section -
                        # are dropped for a cached hit.
                        if col not in hits_df.columns:
                            hits_df[col] = ""
                        hits_df.loc[row_mask, col] = enriched_one.iloc[0][col]

        if not hits_df.empty:
            hits_df["scoring"] = _safe_str(context.get("scoring")) or "cosine"
        return build_details_panel(query=q_row, selected_payload=selected_node,
                                   hits_df=hits_df, query_b=q_row_b)
