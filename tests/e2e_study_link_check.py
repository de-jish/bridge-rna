#!/usr/bin/env python3
"""Browser checks for study links: `/?study=OSD-104` opens on that study.

    /Users/josh/Bridge-RNA/.venv/bin/python tests/e2e_study_link_check.py [--port 8076]

Starts its own server. What a unit test cannot cover: Dash fetches the layout
without the page's query string, so a link only takes effect once
`dcc.Location` has mounted, and the browser's Back button remounts the view.
Design: docs/study-links.md.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from playwright.sync_api import TimeoutError as PlaywrightTimeout
from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tests"))
from guide_screenshots import start_server  # noqa: E402

NOT_AUTOMATED = "Object.defineProperty(navigator, 'webdriver', {get: () => false});"
DEFAULT, LINKED, OTHER = "OSD-100", "OSD-104", "OSD-714"
LINKED_SAMPLE = "Mmus_C57-6J_SLS_FLT_Rep1_M23"
# Holds back the response of every callback writing `window.__hold` by 2.5 s, so
# a slow connection can be had on demand.
SLOW = """const real = window.fetch; window.fetch = async (u, o) => {
  const r = await real(u, o);
  if (window.__hold && o && typeof o.body === 'string'
      && JSON.parse(o.body || '{}').output?.includes(window.__hold))
    await new Promise(done => setTimeout(done, 2500));
  return r; };"""

results: list[tuple[str, bool]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, bool(ok)))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail and not ok else ""),
          flush=True)


def text(page, selector: str) -> str:
    return page.evaluate(
        "s => { const e = document.querySelector(s); return e ? e.innerText : ''; }", selector)


def settles(page, study: str, sample: str | None = None) -> bool:
    """Whether the study picker and the preview both come to rest on `study`."""
    try:
        page.wait_for_function(
            """([study, sample]) => {
              const t = s => (document.querySelector(s) || {innerText: ''}).innerText;
              return t('#study-dropdown').includes(study)
                && t('#sample-preview').includes(study)
                && (!sample || t('#sample-dropdown').includes(sample)); }""",
            arg=[study, sample], timeout=15000)
        page.wait_for_timeout(700)  # and stays there: a late callback must not undo it
    except PlaywrightTimeout:
        return False
    return study in text(page, "#study-dropdown") and study in text(page, "#sample-preview")


def pick(page, study: str) -> None:
    page.evaluate("s => dash_clientside.set_props('study-dropdown', {value: s})", study)


def go(page, search: str) -> None:
    """Change the address the way a callback does, without a page load."""
    page.evaluate("s => dash_clientside.set_props('url', {search: s})", search)


def note(page) -> str:
    return text(page, "#study-link-note").strip()


def shown(page) -> str:
    return " / ".join(text(page, s)[:70].replace("\n", " ")
                      for s in ("#study-dropdown", "#sample-dropdown", "#study-link-note"))


def run(browser, base: str) -> None:
    ctx = browser.new_context(viewport={"width": 1440, "height": 900})
    ctx.add_init_script(SLOW)
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))

    print("\n== opening a link ==", flush=True)
    page.goto(f"{base}/?study={LINKED}", wait_until="load")
    check("a study link opens on that study, with a sample selected",
          settles(page, LINKED, LINKED_SAMPLE), shown(page))
    check("a working link shows no message", not text(page, "#study-link-note").strip(), shown(page))
    page.click("#search-button")
    try:
        page.wait_for_selector("#results-panel tbody tr", timeout=60000)
        found = True
    except PlaywrightTimeout:
        found = False
    query = page.evaluate("JSON.parse(sessionStorage.getItem('hits-store') || '{}').sample_id")
    check("Search works straight from the link, for the linked study's sample",
          found and query == f"{LINKED}|{LINKED_SAMPLE}", f"{query} {shown(page)}")
    page.reload(wait_until="load")
    check("reloading keeps the study", settles(page, LINKED), shown(page))
    page.goto(f"{base}/?study=osd-104", wait_until="load")
    check("a lower-case id works", settles(page, LINKED), shown(page))

    print("\n== the map and back ==", flush=True)
    page.goto(f"{base}/?study={LINKED}", wait_until="load")
    settles(page, LINKED)
    page.click(".app-nav-item:has-text('Map')")
    page.wait_for_selector("#study-dropdown", state="detached", timeout=30000)
    page.go_back()
    check("the browser's Back button returns to the linked study",
          settles(page, LINKED), shown(page))

    print("\n== the reader's own pick ==", flush=True)
    pick(page, OTHER)
    settles(page, OTHER)
    go(page, f"?study={LINKED}&job=x")
    check("an upload adding its job to the address leaves the pick alone",
          settles(page, OTHER), shown(page))
    go(page, "")
    check("dropping the link leaves the pick alone", settles(page, OTHER), shown(page))
    page.go_back()
    page.go_back()
    check("Back to the link, with the view still up, returns to its study",
          settles(page, LINKED), shown(page))
    page.evaluate("window.__hold = 'study-link-store.data'")
    go(page, "?study=OSD-101")
    page.wait_for_timeout(600)
    pick(page, OTHER)
    page.wait_for_timeout(3000)
    check("a study picked while the link is still being read stands",
          settles(page, OTHER), shown(page))
    page.evaluate("window.__hold = 'sample-dropdown.options'")
    pick(page, LINKED)
    page.wait_for_timeout(300)
    page.click("#search-button")
    page.wait_for_timeout(1500)
    check("Search pressed before the study's samples arrive does not answer for the old study",
          "still loading" in text(page, "#search-status"), text(page, "#search-status"))
    page.evaluate("window.__hold = null")

    print("\n== links that cannot be followed ==", flush=True)
    page.goto(f"{base}/?study=OSD-99999", wait_until="load")
    settles(page, DEFAULT)
    said = text(page, "#study-link-note")
    check("a study this tool does not have is named, not silently replaced",
          "OSD-99999" in said and DEFAULT in said, shown(page))
    pick(page, LINKED)
    settles(page, LINKED)
    gone = not note(page)
    pick(page, DEFAULT)
    settles(page, DEFAULT)
    check("the note goes once a study is picked, and stays gone", gone and not note(page), note(page))
    go(page, "")
    pick(page, LINKED)
    settles(page, LINKED)
    page.go_back()
    check("Back to a bad link shows the default study and the note again",
          settles(page, DEFAULT) and "OSD-99999" in note(page), shown(page))
    page.goto(f"{base}/?study=liver", wait_until="load")
    settles(page, DEFAULT)
    check("something that is not a study id says what one looks like",
          "OSD-" in text(page, "#study-link-note"), shown(page))
    page.goto(f"{base}/?study=OSD-462", wait_until="load")
    page.wait_for_timeout(3000)
    check("a study with nothing searchable opens and says why",
          "OSD-462" in text(page, "#study-dropdown")
          and "No sample in OSD-462" in text(page, "#sample-preview"), shown(page))
    page.goto(base + "/", wait_until="load")
    check("the plain address still opens on the default study, silently",
          settles(page, DEFAULT) and not text(page, "#study-link-note").strip(), shown(page))
    check("no page errors", not errors, "; ".join(errors)[:200])
    ctx.close()

    print("\n== a first visit ==", flush=True)
    ctx = browser.new_context(viewport={"width": 1440, "height": 900})
    ctx.add_init_script(NOT_AUTOMATED)
    page = ctx.new_page()
    for path, opens in ((f"/?study={LINKED}", False), ("/", True)):
        page.goto(base + path, wait_until="load")
        page.wait_for_timeout(5000)
        is_open = page.evaluate("document.getElementById('guide').open")
        check("the tour does not cover a linked study" if not opens
              else "the tour still opens on that reader's next ordinary visit", is_open == opens)
    ctx.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8076)
    args = parser.parse_args()
    server = start_server(args.port, Path(tempfile.gettempdir()) / "e2e_study_link_server.log")
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            run(browser, f"http://127.0.0.1:{args.port}")
            browser.close()
    finally:
        server.terminate()
        server.wait(timeout=10)
    failed = [n for n, ok in results if not ok]
    print(f"\n{len(results) - len(failed)} of {len(results)} checks passed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
