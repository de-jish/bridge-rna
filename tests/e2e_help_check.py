#!/usr/bin/env python3
"""Browser checks for the "i" explanations, the welcome card and the guided tour.

    /Users/josh/Bridge-RNA/.venv/bin/python tests/e2e_help_check.py [--port 8075] [--headed]

Starts its own server. Each check prints PASS or FAIL and the script exits
non-zero if any failed, like the other e2e suites. What it covers, and why a
unit test cannot: the popover's focus and dismissal rules, a route change
while one is open, the welcome card opening by itself only once a page has
drawn (the map waits for its first figure), its four ways in and its guided
example, the tour reached from it, blocked storage, keyboard-only use,
reduced motion, and the phone header.

The welcome card skips auto-open under automation (`navigator.webdriver`),
so the first-visit checks pretend not to be automated.
Design: docs/help-and-guide.md.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tests"))
from guide_screenshots import start_server  # noqa: E402

NOT_AUTOMATED = "Object.defineProperty(navigator, 'webdriver', {get: () => false});"
SEEN = "try { localStorage.setItem('bridge-rna-welcome-seen', 'x') } catch (e) {}"
BLOCKED_STORAGE = """Object.defineProperty(window, 'localStorage', {
  get() { throw new DOMException('blocked', 'SecurityError'); } });"""

results: list[tuple[str, bool, str]] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, bool(ok), detail))
    print(f"  {'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail and not ok else ""),
          flush=True)


def popover_state(page) -> dict:
    return page.evaluate("""() => { const p = document.getElementById('info-popover');
      const a = document.activeElement;
      return { open: !!p && !p.hidden, key: p && p.getAttribute('data-key'),
               focus: a && (a.id || a.getAttribute('data-info') || a.className) }; }""")


def guide_state(page) -> dict:
    return page.evaluate("""() => { const d = document.getElementById('guide');
      const c = d.querySelector('.guide-chapter[data-current]');
      return { open: d.open, chapter: c && c.dataset.chapter,
               counter: d.querySelector('.guide-counter').textContent }; }""")


def checks_popover(ctx, base: str) -> None:
    print("\n== the i explanations ==", flush=True)
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(base + "/", wait_until="load")
    page.wait_for_selector("[data-info='osdr-sample']", timeout=60_000)
    page.wait_for_timeout(1500)

    n = page.locator(".info-btn[data-info]").count()
    check("the retrieval view carries at least 15 explanations", n >= 15, str(n))

    button = page.locator("[data-info='number-of-matches']")
    k_before = page.locator("#topk-input").input_value()
    button.click()
    s = popover_state(page)
    check("clicking an i opens its explanation", s["open"] and s["key"] == "number-of-matches", str(s))
    check("focus moves into the popover", s["focus"] == "info-popover", str(s))
    check("the click did not reach the control beside it",
          page.locator("#topk-input").input_value() == k_before)
    check("the explanation shows a code excerpt naming its file",
          "bridge_rna/retrieval.py" in page.locator("#info-popover").inner_text())
    box = page.locator("#info-popover").bounding_box()
    vp = page.viewport_size
    check("the popover is inside the viewport",
          box["x"] >= 0 and box["y"] >= 0 and box["x"] + box["width"] <= vp["width"]
          and box["y"] + box["height"] <= vp["height"], str(box))

    page.keyboard.press("Escape")
    s = popover_state(page)
    check("Esc closes it and returns focus to the button",
          not s["open"] and s["focus"] == "number-of-matches", str(s))

    page.keyboard.press("Enter")
    check("Enter on the focused button reopens it", popover_state(page)["open"])
    page.keyboard.press("Tab")
    page.keyboard.press("Tab")
    page.keyboard.press("Tab")
    s = popover_state(page)
    check("tabbing out of the popover closes it rather than trapping focus",
          not s["open"], str(s))

    button.click()
    page.locator("#results-panel").click(position={"x": 5, "y": 5})
    check("an outside click closes it", not popover_state(page)["open"])

    button.click()
    page.locator("[data-info='osdr-study']").click()
    s = popover_state(page)
    expanded = page.evaluate("""() => [...document.querySelectorAll('.info-btn[aria-expanded="true"]')]
      .map(b => b.dataset.info)""")
    check("only one is open at a time", s["key"] == "osdr-study" and expanded == ["osdr-study"],
          f"{s} {expanded}")

    scrolled = page.evaluate("""() => { const el = [...document.querySelectorAll('aside, main, section, div')]
      .find(n => n.scrollHeight > n.clientHeight + 20 && /(auto|scroll)/.test(getComputedStyle(n).overflowY));
      if (!el) return false; el.scrollTop += 40; return true; }""")
    page.wait_for_timeout(300)
    check("found a panel to scroll", scrolled)
    s = popover_state(page)
    check("a scroll closes it", not s["open"])
    check("and focus that was in it returns to its button", s["focus"] == "osdr-study", str(s))

    page.locator("#mode-tab-cohort").click()
    page.wait_for_timeout(1200)
    page.locator("[data-info='cohort']").click()
    check("an explanation inside a mode panel opens", popover_state(page)["key"] == "cohort")

    # Navigate with a popover open: the header and view are replaced.
    page.locator(".app-nav-item:has-text('Map')").click()
    page.wait_for_selector("[data-info='color-by']", timeout=120_000)
    page.wait_for_timeout(800)
    check("a route change closes the open explanation", not popover_state(page)["open"])
    page.locator("[data-info='color-by']").click()
    check("explanations open on the map after navigating", popover_state(page)["key"] == "color-by")
    page.keyboard.press("Escape")
    page.locator(".app-nav-item:has-text('Retrieve')").click()
    page.wait_for_selector("[data-info='osdr-sample']", timeout=60_000)
    page.locator("[data-info='osdr-sample']").click()
    check("and again after coming back", popover_state(page)["key"] == "osdr-sample")
    page.keyboard.press("Escape")

    # Inspector entries are rendered by a callback.
    page.locator("#mode-tab-sample").click()
    page.locator("#search-button").click()
    page.wait_for_selector("#results-table-wrap tr.result-row", timeout=180_000)
    page.locator("#results-table-wrap tr.result-row td.col-title").first.click()
    page.wait_for_selector("[data-info='match-details']", timeout=60_000)
    page.locator("[data-info='match-details']").click()
    check("the inspector's explanation opens", popover_state(page)["key"] == "match-details")
    head = page.evaluate("""() => document.querySelector('.details-heading').getBoundingClientRect().height""")
    check("the inspector heading stays on one line", head < 32, f"{head:.0f}px")
    check("no page errors", not errors, "; ".join(errors[:3]))
    page.close()


def welcome_open(page) -> bool:
    return page.evaluate("() => !!document.getElementById('welcome')?.open")


def open_tour(page) -> None:
    """The tour is reached through the welcome card, as a reader reaches it."""
    page.locator(".app-guide-btn").click()
    page.wait_for_function("() => document.getElementById('welcome')?.open", timeout=10_000)
    page.locator("#welcome .welcome-tour").click()
    page.wait_for_timeout(400)


def checks_guide(browser, base: str) -> None:
    print("\n== the welcome card and the guided tour ==", flush=True)

    def context(*scripts, **kw):
        ctx = browser.new_context(viewport=kw.pop("viewport", {"width": 1440, "height": 900}), **kw)
        for s in scripts:
            ctx.add_init_script(s)
        return ctx

    # Automated browsers are left alone.
    ctx = context()
    page = ctx.new_page()
    page.goto(base + "/", wait_until="load")
    page.wait_for_selector("#results-panel", timeout=60_000)
    page.wait_for_timeout(2500)
    check("an automated browser is not shown the welcome card or the tour",
          not welcome_open(page) and not guide_state(page)["open"])
    ctx.close()

    # First visit to the retrieval view: the welcome card, not the tour.
    ctx = context(NOT_AUTOMATED)
    page = ctx.new_page()
    errors: list[str] = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(base + "/", wait_until="load")
    page.wait_for_function("() => document.getElementById('welcome')?.open", timeout=40_000)
    check("a first visit opens the welcome card, not the tour", not guide_state(page)["open"])
    focus = page.evaluate("() => document.activeElement.id")
    check("focus starts on the example", focus == "welcome-example", focus)
    inert = page.evaluate("""() => { const b = document.querySelector('#search-button');
      const r = b.getBoundingClientRect();
      const top = document.elementFromPoint(r.left + 5, r.top + 5);
      return !b.contains(top); }""")
    check("the page behind is covered", inert)
    for _ in range(8):
        page.keyboard.press("Tab")
    inside = page.evaluate("() => document.getElementById('welcome').contains(document.activeElement)")
    check("focus stays inside the welcome card", inside)
    page.locator(".welcome-glossary summary").click()
    terms = page.locator("#welcome .welcome-terms dt").count()
    check("the glossary opens and lists its words", terms >= 6, str(terms))
    page.locator("#welcome .welcome-tour").click()
    page.wait_for_timeout(400)
    s = guide_state(page)
    check("Take the full tour opens the tour at the chapter for the page and closes the card",
          s["open"] and not welcome_open(page) and s["chapter"] == "retrieve"
          and s["counter"].startswith("Step 1 of 12"), str(s))
    loaded = page.evaluate("() => [...document.querySelectorAll('#guide img')].filter(i => i.getAttribute('src')).length")
    check("only the current and next screenshots are fetched", loaded == 2, str(loaded))
    focus = page.evaluate("() => document.activeElement.className")
    check("focus starts on Next", "guide-next" in focus, focus)
    page.keyboard.press("ArrowRight")
    check("ArrowRight moves on", guide_state(page)["counter"].startswith("Step 2 of 12"))
    page.keyboard.press("Tab")
    page.keyboard.press("Shift+Tab")
    page.keyboard.press("Shift+Tab")
    page.keyboard.press("Shift+Tab")
    inside = page.evaluate("() => document.getElementById('guide').contains(document.activeElement)")
    check("focus stays inside the open tour", inside)
    page.locator("#guide-tab-map").click()
    s = guide_state(page)
    check("a chapter tab switches chapter and restarts it",
          s["chapter"] == "map" and s["counter"].startswith("Step 1 of 8"), str(s))
    page.keyboard.press("Escape")
    page.wait_for_timeout(300)
    s = guide_state(page)
    focus = page.evaluate("() => document.activeElement.className")
    check("Esc closes it and focus returns to Getting started",
          not s["open"] and "app-guide-btn" in focus, focus)
    page.reload(wait_until="load")
    page.wait_for_selector("#results-panel", timeout=60_000)
    page.wait_for_timeout(3000)
    check("the welcome card opens by itself only once", not welcome_open(page))

    # The header button opens the card from the map too, across a route change.
    page.locator(".app-nav-item:has-text('Map')").click()
    page.wait_for_selector("#retrieval-group, [data-info='color-by']", timeout=120_000)
    open_tour(page)
    s = guide_state(page)
    check("on the map the tour opens at the map chapter", s["open"] and s["chapter"] == "map", str(s))
    for _ in range(7):
        page.keyboard.press("ArrowRight")
    check("the last slide offers Done", page.locator("#guide .guide-next").inner_text().strip() == "Done")
    page.locator("#guide .guide-next").click()
    page.wait_for_timeout(300)
    check("Done closes it", not guide_state(page)["open"])

    # The four ways in.
    page.locator(".app-guide-btn").click()
    page.locator("#welcome-upload").click()
    page.wait_for_function("""() => document.getElementById('mode-tab-upload')
      ?.getAttribute('aria-selected') === 'true'""", timeout=60_000)
    check("Upload my own counts goes from the map to the Upload tab", not welcome_open(page))
    # From the Upload tab, "Search a spaceflight sample" must bring Sample back.
    page.locator(".app-guide-btn").click()
    page.locator("#welcome-search").click()
    try:
        page.wait_for_function("""() => document.getElementById('mode-tab-sample')
          ?.getAttribute('aria-selected') === 'true' &&
          document.getElementById('study-dropdown')?.contains(document.activeElement)""",
                               timeout=30_000)
        ok = True
    except Exception:
        ok = False
    check("Search a spaceflight sample from Upload returns to Sample and focuses the study picker", ok)
    page.locator(".app-guide-btn").click()
    page.locator("#welcome-map").click()
    page.wait_for_function("() => location.pathname.endsWith('/map')", timeout=30_000)
    try:
        page.wait_for_function("""() => document.activeElement?.matches?.('.app-nav a[href="/map"]')""",
                               timeout=30_000)
        ok = True
    except Exception:
        ok = False
    check("Explore the map goes to the map and moves focus there", ok and not welcome_open(page))
    page.locator(".app-guide-btn").click()
    page.locator("#welcome-search").click()
    page.wait_for_function("""() => location.pathname === '/' &&
      document.getElementById('study-dropdown')?.contains(document.activeElement)""", timeout=60_000)
    check("Search a spaceflight sample from the map focuses the study picker", True)
    check("no page errors", not errors, "; ".join(errors[:3]))
    ctx.close()

    # The guided example runs a real search at 30 matches.
    ctx = context(NOT_AUTOMATED)
    page = ctx.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(base + "/", wait_until="load")
    page.wait_for_function("() => document.getElementById('welcome')?.open", timeout=40_000)
    page.locator("#welcome-example").click()
    page.wait_for_function("() => document.querySelectorAll('#results-table-wrap tr.result-row').length >= 30",
                           timeout=60_000)
    # The digest is derived from the stored result after the table, so wait
    # for it rather than reading it the moment the rows arrive.
    try:
        page.wait_for_function("() => document.querySelectorAll('#results-digest .digest-head').length === 2",
                               timeout=20_000)
    except Exception:
        pass
    state = page.evaluate("""() => ({ url: location.search, welcome: document.getElementById('welcome').open,
      k: document.querySelector('#topk-input input, input#topk-input').value,
      heads: [...document.querySelectorAll('#results-digest .digest-head .control-label')].map(n => n.textContent),
      summary: document.getElementById('results-summary').textContent })""")
    check("the example searches at 30 matches and leaves the card closed",
          state["k"] == "30" and not state["welcome"] and "30 matches" in state["summary"], str(state))
    check("the example drops example=1 from the address, so a reload does not search again",
          "example" not in state["url"] and "q=" in state["url"], state["url"])
    check("its result is described by shared terms and disease labels",
          state["heads"] == ["Shared terms", "Disease labels"], str(state["heads"]))
    page.locator(".results-reading summary").click()
    lines = page.locator(".results-reading li").count()
    check("How to read these results opens", lines == 4, str(lines))
    check("no page errors on the example", not errors, "; ".join(errors[:3]))
    # An exact k survives: the slider's own rounding (339 to 340) must not win.
    page.goto(base + "/?q=OSD-714%7CDRS284033&k=339&example=1", wait_until="load")
    page.wait_for_function("() => /339 matches/.test(document.getElementById('results-summary')?.textContent || '')",
                           timeout=60_000)
    k = page.evaluate("() => document.querySelector('#topk-input input, input#topk-input').value")
    check("an exact ?k= is searched exactly", k == "339", k)
    ctx.close()

    # A cold /map waits for its first figure.
    ctx = context(NOT_AUTOMATED)
    page = ctx.new_page()
    page.goto(base + "/map", wait_until="load")
    t0 = time.time()
    page.wait_for_function("() => document.getElementById('welcome')?.open", timeout=60_000)
    ready = page.evaluate("() => document.getElementById('map-skeleton').classList.contains('is-done')")
    check("on a cold /map it waits for the first figure", ready, f"{time.time() - t0:.1f}s")
    ctx.close()

    # Interacting first cancels it.
    ctx = context(NOT_AUTOMATED)
    page = ctx.new_page()
    page.goto(base + "/map", wait_until="load")
    page.wait_for_selector(".app-guide-btn", timeout=60_000)
    page.mouse.click(700, 18)
    page.wait_for_function("() => document.getElementById('map-skeleton')?.classList.contains('is-done')",
                           timeout=120_000)
    page.wait_for_timeout(1500)
    check("a reader who starts clicking first is not interrupted", not welcome_open(page))
    ctx.close()

    # Blocked storage: never opens by itself, still opens by hand, no errors.
    ctx = context(NOT_AUTOMATED, BLOCKED_STORAGE)
    page = ctx.new_page()
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)))
    page.goto(base + "/", wait_until="load")
    page.wait_for_selector("#results-panel", timeout=60_000)
    page.wait_for_timeout(3000)
    check("with storage blocked it does not open by itself", not welcome_open(page))
    page.locator(".app-guide-btn").click()
    page.wait_for_timeout(300)
    check("with storage blocked it still opens by hand", welcome_open(page))
    check("with storage blocked there are no page errors", not errors, "; ".join(errors[:3]))
    ctx.close()

    # Reduced motion.
    ctx = context(SEEN, reduced_motion="reduce")
    page = ctx.new_page()
    page.goto(base + "/", wait_until="load")
    page.wait_for_selector("#results-panel", timeout=60_000)
    page.locator(".app-guide-btn").click()
    card = page.evaluate("() => getComputedStyle(document.getElementById('welcome')).animationName")
    page.locator("#welcome .welcome-tour").click()
    anim = page.evaluate("""() => [getComputedStyle(document.getElementById('guide')).animationName,
      getComputedStyle(document.querySelector('#guide .guide-slide[data-current]')).animationName]""")
    check("under reduced motion nothing animates", anim == ["none", "none"] and card == "none",
          f"{anim} {card}")
    ctx.close()

    # A very short window: the words scroll rather than being cut off.
    ctx = context(SEEN, viewport={"width": 640, "height": 300})
    page = ctx.new_page()
    page.goto(base + "/", wait_until="load")
    page.wait_for_selector("#results-panel", timeout=60_000)
    open_tour(page)
    for _ in range(7):
        page.keyboard.press("ArrowRight")
    page.wait_for_timeout(400)
    reach = page.evaluate("""() => { const b = document.querySelector('#guide .guide-body');
      const t = document.querySelector('#guide .guide-slide[data-current] .guide-slide-body');
      b.scrollTop = b.scrollHeight; const r = t.getBoundingClientRect(), f = b.getBoundingClientRect();
      return r.bottom <= f.bottom + 1; }""")
    check("in a very short window the slide's words can be scrolled to", reach)
    ctx.close()

    # Phone.
    ctx = context(SEEN, viewport={"width": 375, "height": 812}, is_mobile=True, has_touch=True)
    page = ctx.new_page()
    page.goto(base + "/", wait_until="load")
    page.wait_for_selector("#results-panel", timeout=60_000)
    page.wait_for_timeout(800)
    header = page.evaluate("""() => ({ h: document.querySelector('.app-title').getBoundingClientRect().height,
      sw: document.documentElement.scrollWidth,
      name: document.querySelector('.app-guide-btn').innerText })""")
    check("on a phone the title stays on one line and nothing scrolls sideways",
          header["h"] < 30 and header["sw"] <= 375, str(header))
    page.locator(".app-guide-btn").tap()
    page.wait_for_timeout(500)
    box = page.locator("#welcome").bounding_box()
    cols = page.evaluate("() => getComputedStyle(document.querySelector('.welcome-entries')).gridTemplateColumns.split(' ').length")
    check("on a phone the welcome card fits the screen in one column",
          welcome_open(page) and box["width"] <= 375 and box["height"] <= 812 and cols == 1,
          f"{box} cols={cols}")
    page.locator("#welcome .welcome-tour").tap()
    page.wait_for_timeout(500)
    box = page.locator("#guide").bounding_box()
    check("on a phone the tour fits the screen",
          guide_state(page)["open"] and box["width"] <= 375 and box["height"] <= 812, str(box))
    ctx.close()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8075)
    ap.add_argument("--headed", action="store_true")
    args = ap.parse_args()
    log = Path(os.environ.get("TMPDIR", "/tmp")) / "e2e-help-server.log"
    server = start_server(args.port, log)
    try:
        base = f"http://127.0.0.1:{args.port}"
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=not args.headed)
            ctx = browser.new_context(viewport={"width": 1440, "height": 900})
            ctx.add_init_script(SEEN)
            checks_popover(ctx, base)
            ctx.close()
            checks_guide(browser, base)
            browser.close()
    finally:
        server.terminate()
        server.wait(timeout=10)
    failed = [r for r in results if not r[1]]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
