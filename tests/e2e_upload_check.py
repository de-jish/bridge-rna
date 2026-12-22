#!/usr/bin/env python3
"""End-to-end browser check of file ingestion, run in a loop.

Deliberately NOT collected by pytest, for the same reason as `e2e_check.py`:
it boots the real Dash app against the real `cache/`, drives a real browser,
and embeds real samples through the real checkpoint. `tests/test_upload_ingestion.py`
already pins the science (a live embed reproduces the corpus vector at cosine
1.0) and the wiring; what no unit test can tell you is whether a user can
actually drop a file on the page, pick a column, and get the right answer -
twice in a row, without reloading.

The loop is the point. A one-shot upload check passes on a page that leaks
state between runs, and the two failure modes worth catching here are exactly
that: a stale `upload-store` serving the previous file's path, and a stale
column value serving the previous file's column. So every fixture is run
`--cycles` times through one long-lived page, and every cycle must produce
byte-identical hits.

The anchor for correctness is not a golden file. It is the catalog path: the
example CSV is two real columns of OSD-100, both of which are cached OSDR
samples, so the uploaded result must equal what the sample picker returns for
the same sample. Any drift in preprocessing, gene order, or encode settings
breaks that equality, and nothing else in the browser would show it.

    /Users/josh/Bridge-RNA/.venv/bin/python tests/e2e_upload_check.py
        [--port 8077] [--headed] [--cycles 2]
"""
from __future__ import annotations

import argparse
import gzip
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import pandas as pd
from playwright.sync_api import sync_playwright

from server_output import drain_server_output

REPO = Path(__file__).resolve().parent.parent
PY = os.environ.get("MANIFOLD_PYTHON", sys.executable)
EXAMPLE = REPO / "examples" / "osdr_upload_example.csv"
SHOTS = Path(os.environ.get("MANIFOLD_E2E_SHOTS",
                            Path(tempfile.gettempdir()) / "bm-upload-e2e-shots"))

# The two columns of the shipped example, and the OSDR sample_ids they are.
# Both are in `cache/osdr_metadata.parquet`, which is what makes the
# catalog-vs-upload equality check possible.
FLT_COL = "Mmus_C57-6J_EYE_FLT_Rep1_M23"
GC_COL = "Mmus_C57-6J_EYE_GC_Rep1_M33"
FLT_ID = f"OSD-100|{FLT_COL}"
GC_ID = f"OSD-100|{GC_COL}"


# Every match the table lists, in rank order, with the score as the table
# prints it (four decimals). The table replaced the retrieval network as the
# result surface on 2026-10-21; it shows all k rows on one page here, where the
# network hover rounded the score to three decimals.
HITS_JS = """() => [...document.querySelectorAll('#results-table-wrap tr.result-row')]
  .map(tr => [tr.dataset.gsm,
              ((tr.querySelector('td.col-score_a') || {}).innerText || '').trim()])"""

FITS_JS = ("() => document.scrollingElement.scrollHeight"
           " <= document.scrollingElement.clientHeight")


class Checks:
    def __init__(self):
        self.failures: list[str] = []
        self.ran = 0
        self.notes: list[str] = []

    def ok(self, cond: bool, msg: str) -> bool:
        # Counted, because the documented totals used to be hand-written and
        # drifted: the number in the docs was never the number this file ran.
        self.ran += 1
        print(("  OK   " if cond else "  FAIL ") + msg, flush=True)
        if not cond:
            self.failures.append(msg)
        return cond

    def note(self, msg: str) -> None:
        print("  ..   " + msg, flush=True)
        self.notes.append(msg)


# --- fixtures ---------------------------------------------------------------

def build_fixtures(dest: Path) -> dict[str, Path]:
    """Every accepted variation and every rejected one, from the shipped example.

    Generated rather than committed: the repo carries one example file, and the
    nine variants below are mechanical transforms of it, so committing them
    would be nine more things to keep in sync with a format that has one
    source of truth.
    """
    dest.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(EXAMPLE, index_col=0)
    one = df[[FLT_COL]]

    paths: dict[str, Path] = {"example": EXAMPLE}

    p = dest / "single_column.csv"
    one.to_csv(p)
    paths["single"] = p

    p = dest / "versioned_ids.csv"
    v = one.copy()
    v.index = [f"{g}.{(i % 9) + 1}" for i, g in enumerate(v.index)]
    v.index.name = "gene_id"
    v.to_csv(p)
    paths["versioned"] = p

    p = dest / "tab_separated.tsv"
    one.to_csv(p, sep="\t")
    paths["tsv"] = p

    p = dest / "gzipped.csv.gz"
    with gzip.open(p, "wt") as fh:
        one.to_csv(fh)
    paths["gzip"] = p

    # Until 2026-11-04 staging kept only ".gz", so this was parsed with commas.
    p = dest / "tab_separated.tsv.gz"
    with gzip.open(p, "wt") as fh:
        one.to_csv(fh, sep="\t")
    paths["tsv_gzip"] = p

    # Rejections. Human Ensembl IDs are the realistic mistake: a well-formed
    # matrix of the right shape that maps zero orthologs.
    p = dest / "human_ids.csv"
    h = one.copy()
    h.index = [g.replace("ENSMUSG", "ENSG") for g in h.index]
    h.index.name = "gene_id"
    h.to_csv(p)
    paths["human"] = p

    p = dest / "gene_symbols.csv"
    s = one.copy()
    s.index = [f"Gene{i}" for i in range(len(s))]
    s.index.name = "symbol"
    s.to_csv(p)
    paths["symbols"] = p

    p = dest / "no_sample_columns.csv"
    p.write_text("gene_id\nENSMUSG00000000001\nENSMUSG00000000003\n")
    paths["nocols"] = p

    # Words where counts belong. Until 2026-11-04 this passed the header check
    # and the banner showed the embed script's traceback line ("ValueError:
    # could not convert string to float"); found in the UAT walk-through.
    p = dest / "text_cells.csv"
    p.write_text("not,a,counts\nfile,with,text\n")
    paths["text"] = p

    return paths


# --- browser helpers --------------------------------------------------------

def _wait_run(page, indicator: str, timeout: int = 300_000) -> float:
    """Wait out one Dash `running=` cycle on `indicator`, returning its seconds.

    Waiting on the running indicator rather than on the figure changing is
    deliberate: the loop asserts that two consecutive runs produce *identical*
    hits, so "wait until the figure differs" would hang on exactly the case
    this file exists to check.
    """
    t0 = time.time()
    page.wait_for_function(
        f"() => (document.querySelector('{indicator}')||{{}}).innerText",
        timeout=30_000)
    page.wait_for_function(
        f"() => !((document.querySelector('{indicator}')||{{}}).innerText || '').trim()",
        timeout=timeout)
    page.wait_for_timeout(400)
    return time.time() - t0


def banner(page) -> tuple[str, str]:
    el = page.locator("#search-status .status-banner").first
    if el.count() == 0:
        return "", ""
    return el.inner_text().strip(), (el.get_attribute("class") or "")


def same_answer(got: list[tuple[str, str]], want: list[tuple[str, str]],
                tol: float = 2e-4) -> bool:
    """Same matches in the same order, scores equal to display precision.

    A live-embedded upload differs from the precomputed vector by up to about
    8e-5 per coordinate (plain cosine 0.999999997), measured on the shipped
    example. Under plain cosine that moved scores by ~2e-6, inside the fourth
    decimal shown; whitening magnifies it to ~2e-5, which can flip that
    decimal. The ranking is what an upload must reproduce, and does.
    """
    if [g for g, _ in got] != [g for g, _ in want]:
        return False
    try:
        return all(abs(float(a) - float(b)) <= tol for (_, a), (_, b) in zip(got, want))
    except ValueError:
        return got == want


def read_hits(page) -> list[tuple[str, str]]:
    """[(gsm, score-as-shown)] in the table's rank order."""
    return [(str(gsm), score or "?") for gsm, score in page.evaluate(HITS_JS) or []]


def query_identity(page, expected: str) -> str:
    """The inspector's text once it describes the query that just ran.

    With nothing selected the inspector describes the query, and its Sample ID
    is what the network's query node used to carry in its hover. It is filled
    by a clientside pick plus a server render after the table lands, so wait
    for the id rather than for a duration; a miss returns what is there.
    """
    try:
        page.wait_for_function(
            "id => (document.querySelector('#details-panel') || {innerText: ''})"
            ".innerText.includes(id)", arg=expected, timeout=60_000)
    except Exception:
        pass
    return page.locator("#details-panel").inner_text()


def _table_update(response) -> bool:
    """The table callback a new result (not a filter or a page) caused."""
    if (response.request.method != "POST"
            or "/_dash-update-component" not in response.url):
        return False
    try:
        payload = response.request.post_data_json or {}
    except Exception:
        return False
    return ("results-table-wrap.children" in str(payload.get("output", ""))
            and "results-store.data" in payload.get("changedPropIds", []))


def settle_table(page, response) -> None:
    """Wait until the table shows the rows the awaited response was built from.

    The rows come from the request's own `results-store` input. Two runs that
    must produce identical hits are what this file asserts, so "wait until the
    table changes" would hang on exactly the case it exists to check, and
    "wait until it has rows" would read the previous run's table.
    """
    rows: list = []
    for item in (response.request.post_data_json or {}).get("inputs", []):
        if (isinstance(item, dict) and item.get("id") == "results-store"
                and item.get("property") == "data"):
            rows = (item.get("value") or {}).get("rows") or []
    expected = [str(r.get("gsm")) for r in rows][:50]
    page.wait_for_function(
        """exp => { const got = [...document.querySelectorAll(
                      '#results-table-wrap tr.result-row')].map(tr => tr.dataset.gsm);
                    return got.length === exp.length
                        && got.every((g, i) => g === exp[i]); }""",
        arg=expected, timeout=60_000)


def open_mode(page, key: str) -> None:
    """Bring one query source on screen.

    The rail used to stack the sample picker and the upload dropzone; it is a
    Sample / Cohort / Upload tablist now, so a check that drives the upload
    controls has to open Upload first, exactly as a user does. Clicking an
    already-active tab is harmless, so this is safe to call unconditionally.
    """
    tab = page.locator(f"#mode-tab-{key}")
    if "is-active" not in (tab.get_attribute("class") or ""):
        tab.click()
        page.wait_for_selector(f"#mode-panel-{key}", state="visible", timeout=30_000)
        page.wait_for_timeout(400)


def upload(page, path: Path) -> None:
    open_mode(page, "upload")
    page.set_input_files("#upload-counts input[type=file]", str(path))
    page.wait_for_timeout(1200)


def upload_notice(page) -> tuple[str, str]:
    """The rail's upload slot: a preview on success, a banner on rejection.

    Upload-time failures (undecodable, oversized, unparseable, no sample
    columns) land here rather than in `#search-status`, because they happen
    before any search exists to report on.
    """
    el = page.locator("#upload-preview")
    if el.count() == 0:
        return "", ""
    inner = el.locator(".status-banner").first
    cls = (inner.get_attribute("class") or "") if inner.count() else ""
    return el.inner_text().strip(), cls


def pick_column(page, column: str) -> None:
    """Choose a sample column from the dropdown, the way a user does.

    Two Dash 4 details make this fussier than it looks. The open menu is
    portaled to a `.dash-dropdown-content` at the end of the body rather than
    nested in the component, so typing at the closed trigger is a silent no-op.
    And each option is a `<label>` wrapping a `<span>`, so Playwright's
    `:text-is()` never matches it - that engine matches only the deepest element
    holding the text. Compare the option's own text instead.
    """
    page.locator("#upload-sample-column .dash-dropdown-trigger").click()
    # Wait for an option, not just for the portal: the container mounts a frame
    # before its options do, and catching it in between reads as an empty menu.
    page.wait_for_selector(".dash-dropdown-content .dash-options-list-option",
                           timeout=10_000)
    page.wait_for_timeout(250)
    opts = page.locator(".dash-dropdown-content .dash-options-list-option")
    for i in range(opts.count()):
        if opts.nth(i).inner_text().strip() == column:
            opts.nth(i).click()
            page.wait_for_timeout(400)
            return
    raise AssertionError(
        f"column {column!r} not offered; menu has "
        f"{[opts.nth(i).inner_text().strip() for i in range(opts.count())]}")


def picked_column(page) -> str:
    return page.locator("#upload-sample-column .dash-dropdown-value").inner_text().strip()


JOB_IN_URL_JS = "() => (location.search.match(/[?&]job=([A-Za-z0-9_-]{22})/) || [])[1] || ''"


def job_in_url(page) -> str:
    return page.evaluate(JOB_IN_URL_JS)


def wait_job_final(page, job: str, timeout: int = 300_000) -> str:
    """Wait until this job's card is finished; return "done" or "ended"."""
    page.wait_for_function(
        """id => !!document.querySelector(
             `.job-card[data-job="${id}"].is-done, .job-card[data-job="${id}"].is-ended`)""",
        arg=job, timeout=timeout)
    return "done" if page.locator(f'.job-card[data-job="{job}"].is-done').count() else "ended"


def wait_job_shown(page, job: str) -> None:
    """Wait until hits-store holds this job's result and the table draws its rows.

    The result reaches the table through the browser (job-result-store, the
    hand-off gate, hits-store, then the server's results-store), so the check
    is on what the page holds rather than on one response.
    """
    page.wait_for_function(
        "id => (sessionStorage.getItem('hits-store') || '').includes(`\"job_id\": \"${id}\"`)"
        " || (sessionStorage.getItem('hits-store') || '').includes(`\"job_id\":\"${id}\"`)",
        arg=job, timeout=60_000)
    page.wait_for_function(
        """() => { let hits = [];
                   try { hits = JSON.parse(sessionStorage.getItem('hits-store')).hits || []; }
                   catch (e) { return false; }
                   const exp = hits.map(h => String(h.gsm)).slice(0, 50);
                   const got = [...document.querySelectorAll(
                       '#results-table-wrap tr.result-row')].map(tr => tr.dataset.gsm);
                   return got.length === exp.length && got.every((g, i) => g === exp[i]); }""",
        timeout=60_000)
    page.wait_for_timeout(300)


def start_upload_job(page) -> str:
    """Click Embed & search and return the new job's id, from the URL."""
    open_mode(page, "upload")
    before = job_in_url(page)
    page.locator("#upload-search-button").click()
    page.wait_for_function(
        "old => { const m = location.search.match(/[?&]job=([A-Za-z0-9_-]{22})/);"
        " return !!m && m[1] !== old; }", arg=before, timeout=30_000)
    return job_in_url(page)


def upload_search(page) -> float:
    """Run an upload search as a user does: submit, follow the job, see the table.

    Returns the seconds from click to final state. A failed job leaves the
    table as it was; `job_banner` reads its reason.
    """
    t0 = time.time()
    job = start_upload_job(page)
    if wait_job_final(page, job) == "done":
        wait_job_shown(page, job)
    return time.time() - t0


def job_banner(page) -> tuple[str, str]:
    """The job card's own banner: the failure reason, or the waiting summary."""
    el = page.locator("#upload-job-panel .status-banner").first
    if el.count() == 0:
        return "", ""
    return el.inner_text().strip(), (el.get_attribute("class") or "")


def catalog_search(page) -> float:
    open_mode(page, "sample")
    with page.expect_response(_table_update, timeout=300_000) as table_info:
        page.locator("#search-button").click()
        secs = _wait_run(page, "#query-running-indicator")
    settle_table(page, table_info.value)
    return secs


SEARCHED_AT_JS = """() => { try { return JSON.parse(sessionStorage.getItem('hits-store'))
                                     .searched_at || null; } catch (e) { return null; } }"""


def rerun_same_search(page) -> None:
    """Click Search again for the sample already on screen: an identical result.

    The table does not change, so this waits for the payload's own
    `searched_at` instead, which is what moves hits-store's timestamp.
    """
    open_mode(page, "sample")
    before = page.evaluate(SEARCHED_AT_JS)
    page.locator("#search-button").click()
    page.wait_for_function(f"() => ({SEARCHED_AT_JS})() !== {before!r}".replace("None", "null"),
                           timeout=300_000)
    page.wait_for_timeout(500)


def consumer_alive(jobs_dir: Path, wait_s: float = 10.0) -> bool:
    """Whether this suite's own consumer still holds its lock.

    Asked of the lock file, not of the process table: a consumer of another
    app or another suite on this machine is none of this check's business.
    """
    import fcntl
    lock = jobs_dir / "consumer.lock"
    if not lock.exists():
        return False
    deadline = time.monotonic() + wait_s
    fd = os.open(lock, os.O_RDWR)
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(fd, fcntl.LOCK_UN)
                return False
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    return True
                time.sleep(0.25)
    finally:
        os.close(fd)


def wait_hits(page, expected, timeout_s: float = 30.0) -> list[tuple[str, str]]:
    """The table once it shows `expected`, or what it shows at the deadline.

    The table and the job card are drawn by separate callbacks, so after a
    reload one can appear before the other.
    """
    deadline = time.monotonic() + timeout_s
    while True:
        rows = read_hits(page)
        if rows == expected or time.monotonic() >= deadline:
            return rows
        page.wait_for_timeout(250)


# --- the run ----------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8077,
                    help="also uses the next port up, for a second server")
    ap.add_argument("--headed", action="store_true")
    ap.add_argument("--cycles", type=int, default=2,
                    help="How many times to run the whole fixture set.")
    args = ap.parse_args()
    SHOTS.mkdir(parents=True, exist_ok=True)
    c = Checks()

    if not EXAMPLE.exists():
        print(f"missing {EXAMPLE}")
        return 1

    tmp = Path(tempfile.mkdtemp(prefix="bm-upload-fixtures-"))
    fx = build_fixtures(tmp)
    print(f"fixtures in {tmp}")

    # Every server this run starts shares one private job table, the way two
    # Gunicorn workers share `.runtime/jobs`, and none touches the real one.
    jobs_dir = tmp / "jobs"
    env = {**os.environ, "BRIDGE_RNA_JOBS_DIR": str(jobs_dir)}
    server = subprocess.Popen(
        [PY, "app.py", "--port", str(args.port)], cwd=REPO, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    second = None
    try:
        t0 = time.time()
        while time.time() - t0 < 180:
            line = server.stdout.readline()
            if not line:
                break
            print("    [server] " + line.rstrip(), flush=True)
            if "serving on" in line:
                break
        else:
            print("server never announced itself")
            return 1
        drain_server_output(server)

        with sync_playwright() as p:
            browser = p.chromium.launch(headless=not args.headed)
            page = browser.new_page(viewport={"width": 1680, "height": 1010})
            console_errors: list[str] = []
            page.on("console", lambda m: console_errors.append(m.text)
                    if m.type == "error" else None)
            page.on("pageerror", lambda e: console_errors.append(str(e)))

            # --- truth: what the catalog path returns for the same samples ---
            print("\n=== 0. the catalog answers, which the uploads must match ===")
            truth: dict[str, list[tuple[str, str]]] = {}
            for sid in (FLT_ID, GC_ID):
                page.goto(f"http://127.0.0.1:{args.port}/?q={sid}", wait_until="load")
                page.wait_for_selector(".sample-preview", timeout=60_000)
                page.wait_for_timeout(1200)
                secs = catalog_search(page)
                hits = read_hits(page)
                truth[sid] = hits
                msg, kind = banner(page)
                c.ok(len(hits) > 0, f"catalog search for {sid} drew {len(hits)} hits "
                                    f"in {secs:.1f}s")
                c.ok("precomputed OSDR embedding" in msg,
                     f"the catalog banner names the cached path: {msg[:70]}")
                c.ok("status-good" in kind, "the catalog banner is a success banner")

            c.ok(truth[FLT_ID] != truth[GC_ID],
                 "the two example columns are genuinely different samples")

            # --- the loop ------------------------------------------------------
            # Every result of every cycle, keyed by step, so a later cycle can be
            # held against cycle 1 as a whole rather than at one arbitrary point.
            transcripts: dict[int, list[tuple[str, Any]]] = {}
            for cycle in range(1, args.cycles + 1):
                print(f"\n=== cycle {cycle} of {args.cycles} ===")
                tape: list[tuple[str, Any]] = []
                transcripts[cycle] = tape

                # 1. the shipped example, both columns, no reload between them.
                print("\n--- 1. the shipped example, column picker, both columns ---")
                upload(page, fx["example"])
                preview = page.locator("#upload-preview").inner_text()
                c.ok("2 sample columns" in preview,
                     f"the preview reports both columns: {preview.strip()[:60]!r}")
                c.ok(page.locator("#upload-column-control").is_visible(),
                     "the column picker is shown when there is a choice")
                c.ok(not page.locator("#upload-search-button").is_disabled(),
                     "the search button is armed once a file is loaded")

                for column, sid in ((FLT_COL, FLT_ID), (GC_COL, GC_ID)):
                    pick_column(page, column)
                    held = picked_column(page)
                    c.ok(held == column,
                         f"the column picker holds {column} (shows {held!r})")
                    secs = upload_search(page)
                    hits = read_hits(page)
                    msg, kind = banner(page)
                    c.ok(same_answer(hits, truth[sid]),
                         f"uploaded {column} returns exactly the catalog result for "
                         f"{sid} ({len(hits)} hits, {secs:.1f}s)")
                    # This tab searched this file and column in an earlier
                    # cycle, so its saved embedding is reused, and the banner
                    # must say so rather than claim a live embed.
                    wording = ("saved by an earlier search" if cycle > 1
                               else "uploaded counts matrix live")
                    c.ok("status-good" in kind and wording in msg,
                         f"the banner names the uploaded path ({wording!r}): {msg[:80]}")
                    # The network's query node carried this id in its hover; the
                    # network is no longer drawn by default, and the inspector,
                    # which describes the query until a match is selected, is
                    # where the id is read now.
                    upload_id = f"UPLOAD|{EXAMPLE.name}::{column}"
                    shown = query_identity(page, upload_id)
                    c.ok(upload_id in shown,
                         f"the inspector identifies the query as the uploaded "
                         f"column: {' '.join(shown.split())[:70]!r}")
                    c.ok(page.evaluate(FITS_JS),
                         "the view still fits the window after an uploaded search")
                    tape.append((f"example::{column}", hits))
                if cycle == 1:
                    page.screenshot(path=str(SHOTS / "01-upload-result.png"))

                # 2. every accepted variation must give the FLT answer exactly.
                print("\n--- 2. accepted format variations ---")
                for name in ("single", "versioned", "tsv", "gzip", "tsv_gzip"):
                    upload(page, fx[name])
                    if name == "single":
                        c.ok(not page.locator("#upload-column-control").is_visible(),
                             "the column picker hides again for a one-sample file")
                    secs = upload_search(page)
                    hits = read_hits(page)
                    c.ok(same_answer(hits, truth[FLT_ID]),
                         f"{name}: identical to the catalog answer ({secs:.1f}s)")
                    tape.append((name, hits))

                # 3. rejections say why, and draw nothing.
                print("\n--- 3. rejections ---")
                for name, expect in (("human", "ortholog"),
                                     ("symbols", "ortholog"),
                                     ("nocols", "sample columns"),
                                     ("text", "holds text where counts were expected")):
                    upload(page, fx[name])
                    if name in ("nocols", "text"):
                        # Rejected before any search: the notice is in the rail's
                        # upload slot, not in the search-status banner.
                        msg, kind = upload_notice(page)
                        c.ok("status-error" in kind and expect in msg.lower(),
                             f"{name}: rejected at upload time: {msg[:80]}")
                        c.ok("Error" not in msg and "Traceback" not in msg,
                             f"{name}: the reason is a sentence, not a Python error")
                        c.ok(page.locator("#upload-search-button").is_disabled(),
                             f"{name}: the search button stays disabled")
                        c.ok(not page.locator("#upload-column-control").is_visible(),
                             f"{name}: no column picker is offered for a rejected file")
                        tape.append((f"reject::{name}", msg))
                        if cycle == 1:
                            page.screenshot(path=str(SHOTS / "02-upload-rejected.png"))
                        continue
                    before_hits = read_hits(page)
                    upload_search(page)
                    msg, kind = job_banner(page)
                    hits = read_hits(page)
                    c.ok("status-error" in kind and expect in msg.lower(),
                         f"{name}: the job card gives the reason: {msg[:90]}")
                    c.ok("Traceback" not in msg,
                         f"{name}: the reason is a sentence, not a Python error")
                    # A failed upload is not a result: the table keeps the last
                    # one, whose own summary line names its query.
                    c.ok(hits == before_hits,
                         f"{name}: the earlier result stays in the table untouched")
                    c.ok(not banner(page)[0],
                         f"{name}: no stale success line is left under the card")
                    c.ok(page.evaluate(FITS_JS),
                         f"{name}: the view still fits the window after a rejection")
                    tape.append((f"reject::{name}", msg))

                # 4. recovery: a good file after a rejected one still works.
                print("\n--- 4. recovery after a rejection ---")
                upload(page, fx["single"])
                upload_search(page)
                hits = read_hits(page)
                c.ok(same_answer(hits, truth[FLT_ID]),
                     "a valid upload right after a rejected one is correct again")
                tape.append(("recovery", hits))

                # 5. the whole cycle, held against the first one.
                if cycle > 1:
                    same = tape == transcripts[1]
                    c.ok(same, f"cycle {cycle} reproduces cycle 1 step for step "
                               f"({len(tape)} recorded steps)")
                    if not same:
                        for (k1, v1), (k2, v2) in zip(transcripts[1], tape):
                            if (k1, v1) != (k2, v2):
                                print(f"     drift at {k1}: {v1} -> {v2}")

            # --- staged uploads must not accumulate --------------------------
            # Measured while the server is still up, because that is the
            # property that matters: one session doing ~20 uploads must leave
            # one staged file, not twenty. (The first version of this feature
            # left every one of them, and they outlived the process.) Only
            # this run's server is counted - another app on the machine has
            # staging directories of its own - and it is measured before the
            # job section, which reloads pages: a reloaded tab forgets its
            # upload-store, and its file is reaped by age instead
            # (`callbacks.STAGED_UPLOAD_TTL_S`, pinned in test_upload_ingestion).
            print("\n=== staging ===")
            staged = sorted(Path(tempfile.gettempdir())
                            .glob(f"bridge_rna_uploads_{server.pid}_*/upload_*"))
            n_up = args.cycles * 10
            print(f"     {len(staged)} staged file(s) after ~{n_up} uploads")
            c.ok(len(staged) <= 1,
                 f"one session's uploads leave at most one staged file "
                 f"({len(staged)} found after ~{n_up})")
            c.ok(not list(Path(tempfile.gettempdir()).glob("bridge_upload_*")),
                 "nothing is staged outside the app's own upload directory")

            # --- 6. the job: links, closing the page, cancel, two workers -----
            print("\n=== 6. upload jobs ===")
            base = f"http://127.0.0.1:{args.port}"
            df = pd.read_csv(EXAMPLE, index_col=0)

            def fresh(tag: str) -> Path:
                """The FLT column under a new header: new bytes, so nothing is reused."""
                q = tmp / f"fresh_{tag}.csv"
                df[[FLT_COL]].rename(columns={FLT_COL: f"retina_{tag}"}).to_csv(q)
                return q

            # a. the stages that actually ran, each with its time.
            upload(page, fresh("stages"))
            job = start_upload_job(page)
            page.wait_for_selector(f'.job-card[data-job="{job}"] .job-stage.is-current',
                                   timeout=30_000)
            c.ok(page.locator("#results-job-strip").is_visible(),
                 "the Matches panel says an upload search is under way")
            c.ok("keeps running if you close the page" in
                 page.locator("#upload-job-panel").inner_text(),
                 "the card says the search survives closing the page")
            wait_job_final(page, job)
            wait_job_shown(page, job)
            stages = page.evaluate(
                "() => [...document.querySelectorAll('#upload-job-panel .job-stage.is-done')]"
                ".map(li => [...li.children].map(e => e.textContent.trim()).join(' '))")
            c.ok(len(stages) >= 5 and all(re.search(r"\d s$", x) for x in stages),
                 f"every stage that ran is listed with its time: {stages}")
            c.ok(not page.locator("#results-job-strip").is_visible(),
                 "the strip goes once the search has finished")
            fresh_hits = read_hits(page)
            c.ok(same_answer(fresh_hits, truth[FLT_ID]),
                 "a fresh file's job returns the catalog answer")
            link = f"{base}/?job={job}"

            # b. the link, in a browser with none of this session's state.
            other = browser.new_context(viewport={"width": 1440, "height": 900})
            reader = other.new_page()
            reader.goto(link, wait_until="load")
            wait_job_final(reader, job, timeout=60_000)
            wait_job_shown(reader, job)
            c.ok(read_hits(reader) == fresh_hits,
                 "the link reopens the identical result in a fresh browser")
            msg, _ = banner(reader)
            c.ok("uploaded counts matrix live" in msg,
                 f"and the status line names the uploaded path: {msg[:70]}")
            c.ok(reader.locator("#job-cancel").count() == 0,
                 "a reader holding only the link is offered no Cancel")
            other.close()

            # c. close the page mid-search; the job finishes anyway.
            upload(page, fresh("closed"))
            closed_job = start_upload_job(page)
            page.goto(f"{base}/", wait_until="load")   # the tab moves away
            ctx2 = browser.new_context(viewport={"width": 1440, "height": 900})
            back = ctx2.new_page()
            back.goto(f"{base}/?job={closed_job}", wait_until="load")
            c.ok(wait_job_final(back, closed_job) == "done",
                 "a search whose page was closed still finishes")
            wait_job_shown(back, closed_job)
            c.ok(same_answer(read_hits(back), truth[FLT_ID]),
                 "and its link shows the right answer afterwards")
            ctx2.close()

            # d. cancel stops the embed and keeps the table.
            page.goto(f"{base}/", wait_until="load")
            # This tab still follows the job it submitted, link or no link.
            wait_job_final(page, closed_job)
            wait_job_shown(page, closed_job)
            c.ok(True, "a reloaded tab picks its own job back up without the link")
            kept = read_hits(page)
            upload(page, fresh("cancel"))
            cancel_job = start_upload_job(page)
            page.wait_for_selector(f'.job-card[data-job="{cancel_job}"] #job-cancel',
                                   timeout=30_000)
            page.locator("#job-cancel").click()
            c.ok(wait_job_final(page, cancel_job, timeout=60_000) == "ended"
                 and "cancelled" in page.locator("#upload-job-panel").inner_text().lower(),
                 "Cancel search stops the job and says so")
            c.ok(read_hits(page) == kept, "cancelling leaves the table as it was")
            leftover = sorted(x.name for x in (jobs_dir / cancel_job).iterdir())
            c.ok(not any(n.startswith("input") for n in leftover),
                 f"a cancelled job's counts are deleted ({leftover})")

            # e. a newer search wins; the finished upload is offered, not forced.
            # The newer search is the *same* sample search run again, whose
            # result is identical: dcc.Store moves its timestamp only on a
            # change, which is why every search payload carries searched_at.
            catalog_search(page)
            catalog = read_hits(page)
            upload(page, fresh("gate"))
            gate_job = start_upload_job(page)
            rerun_same_search(page)
            wait_job_final(page, gate_job)
            page.wait_for_selector("#job-show-results", timeout=30_000)
            c.ok(read_hits(page) == catalog,
                 "an upload finishing after a newer (identical) search does not replace it")
            page.reload(wait_until="load")
            page.wait_for_selector("#job-show-results", timeout=30_000)
            c.ok(wait_hits(page, catalog) == catalog,
                 "after a reload the upload is still offered, and still not forced")
            page.locator("#job-show-results").click()
            wait_job_shown(page, gate_job)
            c.ok(same_answer(read_hits(page), truth[FLT_ID]),
                 "Show these results then brings the upload's result in")

            # f. an unknown link says so plainly.
            page.goto(f"{base}/?job={'A' * 22}", wait_until="load")
            page.wait_for_selector('.job-card[data-job="' + "A" * 22 + '"]', timeout=30_000)
            c.ok("not valid, or its result has expired" in
                 page.locator("#upload-job-panel").inner_text(),
                 "an unknown or expired link says so")
            page.locator("#job-dismiss").click()
            page.wait_for_function("() => !/job=/.test(location.search)", timeout=10_000)
            c.ok(True, "Dismiss clears the link from the address bar")

            # g. two server processes, one job table: submit on one, poll on the other.
            port2 = args.port + 1
            second = subprocess.Popen(
                [PY, "app.py", "--port", str(port2)], cwd=REPO, env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            t0 = time.time()
            while time.time() - t0 < 180:
                line = second.stdout.readline()
                if not line or "serving on" in line:
                    break
            drain_server_output(second)
            upload(page, fresh("workers"))
            worker_job = start_upload_job(page)
            ctx3 = browser.new_context(viewport={"width": 1440, "height": 900})
            elsewhere = ctx3.new_page()
            elsewhere.goto(f"http://127.0.0.1:{port2}/?job={worker_job}", wait_until="load")
            c.ok(wait_job_final(elsewhere, worker_job) == "done",
                 "a job submitted on one server process is followed on another")
            wait_job_shown(elsewhere, worker_job)
            wait_job_final(page, worker_job)
            wait_job_shown(page, worker_job)
            c.ok(read_hits(elsewhere) == read_hits(page),
                 "and both processes show the identical result")
            ctx3.close()

            # h. what is left on disk: results and vectors only, all private.
            files = [f for f in jobs_dir.rglob("*") if f.is_file()
                     and f.parent != jobs_dir]
            c.ok(not [f for f in files if f.name.startswith("input")],
                 "no uploaded counts are kept once their jobs end")
            loose = [f"{f.name} {oct(f.stat().st_mode & 0o777)}" for f in files
                     if f.stat().st_mode & 0o077]
            c.ok(not loose, f"every job file is private to the server user {loose[:3]}")
            c.ok(not consumer_alive(jobs_dir),
                 "the consumer exits once the queue is empty")

            print("\n=== console ===")
            real = [e for e in console_errors
                    if "favicon" not in e.lower() and "_dash-component-suites" not in e]
            for e in real[:10]:
                print(f"     {e[:160]}")
            c.ok(not real, f"no console errors ({len(real)} seen)")

            browser.close()
    finally:
        if second is not None:
            second.terminate()
            try:
                second.wait(timeout=10)
            except subprocess.TimeoutExpired:
                second.kill()
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()

    # `terminate()` is SIGTERM, which is how a supervisor stops a server and is
    # exactly the shutdown `atexit` does not cover, so the killed server's
    # staging directory is expected to still be there. What must hold is that
    # the next run reaps it - which is the guarantee, checked against a real
    # abandoned directory rather than a synthetic one.
    time.sleep(1.0)
    sys.path.insert(0, str(REPO))
    from bridge_rna.callbacks import _sweep_abandoned_upload_dirs

    def _describe(dirs) -> str:
        """Name each staging directory, its owner PID, and whether that PID lives.

        "reaped 1, 1 left" is not a diagnosis: it says a directory survived
        without saying whose it was, and the whole mechanism turns on the PID in
        the name. This is what it took to find out that the survivor belongs to
        this very process.
        """
        out = []
        for d in dirs:
            m = re.match(r"bridge_rna_uploads_(\d+)_", d.name)
            pid = int(m.group(1)) if m else None
            if pid is None:
                state = "unparseable"
            elif pid == os.getpid():
                state = "this checker"
            else:
                try:
                    os.kill(pid, 0)
                    state = "alive"
                except ProcessLookupError:
                    state = "dead"
                except OSError:
                    state = "not ours"
            out.append(f"{d.name} (pid {pid}, {state})")
        return "; ".join(out) or "none"

    def _owner_is_dead(d: Path) -> bool:
        m = re.match(r"bridge_rna_uploads_(\d+)_", d.name)
        if not m:
            return False
        pid = int(m.group(1))
        if pid <= 0 or pid == os.getpid():
            return False
        try:
            os.kill(pid, 0)
            return False
        except ProcessLookupError:
            return True
        except OSError:
            return False

    left = sorted(Path(tempfile.gettempdir()).glob("bridge_rna_uploads_*"))
    c.note(f"after SIGTERM: {_describe(left)}")
    abandoned = [d for d in left if _owner_is_dead(d)]
    reaped = set(_sweep_abandoned_upload_dirs())
    still = sorted(Path(tempfile.gettempdir()).glob("bridge_rna_uploads_*"))
    orphaned = [d for d in still if _owner_is_dead(d)]

    # The guarantee is "every directory whose owner is gone is reaped", not
    # "the temp directory is empty". Those are not the same claim, and asserting
    # the second one made this check fail whenever anything else on the machine
    # was holding a staging directory of its own - `pytest tests/ -q` does
    # exactly that, because two upload tests call `_stage_upload`, so running
    # the suites concurrently failed a check about a bug that was not there.
    # A live owner's directory surviving is the mechanism working: PID reuse can
    # only make a dead directory look alive and delay its cleanup by one run, and
    # it must never let one process remove another's staged file.
    c.ok(bool(abandoned), f"the SIGTERMed server left one to reap: {_describe(abandoned)}")
    c.ok(all(d in reaped and not d.exists() for d in abandoned),
         f"and the next run reaps every abandoned directory (reaped {len(reaped)})")
    c.ok(not orphaned,
         f"leaving nothing behind whose owner is gone: {_describe(orphaned)}")

    print("\n" + "=" * 62)
    for n in c.notes:
        print("NOTE: " + n)
    if c.failures:
        for f in c.failures:
            print("FAIL: " + f)
        print(f"UPLOAD E2E FAILED ({len(c.failures)} of {c.ran} checks)")
        return 1
    print(f"ALL {c.ran} UPLOAD E2E CHECKS PASSED (screenshots in {SHOTS})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
