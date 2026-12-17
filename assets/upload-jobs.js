/* The browser half of upload jobs (bridge_rna/upload_job_view.py).
 *
 * Four things live here because only the browser can do them:
 *
 * - handOff, the gate between a finished job and the results on screen. It
 *   reads hits-store's timestamp at the instant it writes, so a sample or
 *   cohort search run after the upload was submitted is never overwritten,
 *   whatever order the server's responses arrived in. A job opened from its
 *   link counts from the moment it was opened; whether its result is already
 *   on screen is read from hits-store itself, never from a stored flag.
 * - the clocks. The server redraws the job card only when a stage changes;
 *   between redraws each [data-elapsed-base] span counts up from the value the
 *   server measured, so the card is never a frozen number, and the estimate
 *   beside it admits when a search has run past it.
 * - bringing a new job's step list into view, because only the browser
 *   knows where the reader's window ends.
 * - Copy link, because the clipboard is a browser API.
 */
(function () {
  "use strict";

  function stampOf(value) {
    return typeof value === "number" ? value : -1;
  }

  window.dash_clientside = Object.assign({}, window.dash_clientside, {
    uploadJobs: {
      handOff: function (result, state, stamp, hits) {
        const skip = window.dash_clientside.no_update;
        if (!result || !state || result.id !== state.id) {
          return [skip, skip];
        }
        // Already on screen (a reload, or the link reopened): nothing to write.
        if (hits && hits.job_id === state.id) {
          return [skip, Object.assign({}, state, {handoff: "done"})];
        }
        // Nothing searched since this job was submitted or its link opened:
        // the reader is still waiting for it.
        if (stampOf(stamp) === stampOf(state.hits_stamp)) {
          return [result.payload, Object.assign({}, state, {handoff: "done"})];
        }
        // A newer search is on screen: offer this one, never overwrite.
        return [skip, Object.assign({}, state, {handoff: "waiting"})];
      },
    },
  });

  // --- clocks ---------------------------------------------------------------

  const seen = new WeakMap();

  function clock(seconds) {
    const s = Math.max(0, Math.floor(seconds));
    const m = Math.floor(s / 60);
    return m + ":" + String(s % 60).padStart(2, "0");
  }

  // Seconds since the server measured `base`, counted from when this browser
  // first saw that value on this element.
  function elapsedFrom(el, attr, now) {
    const base = el.getAttribute(attr);
    let entry = seen.get(el);
    if (!entry || entry.base !== base) {
      entry = {base: base, t0: now};
      seen.set(el, entry);
    }
    return parseFloat(base) + (now - entry.t0) / 1000;
  }

  function tick() {
    const now = Date.now();
    document.querySelectorAll("[data-elapsed-base]").forEach(function (el) {
      const text = clock(elapsedFrom(el, "data-elapsed-base", now));
      if (el.textContent !== text) el.textContent = text;
    });
    // "usually about 19 s" stops being true once the clock passes 19 s.
    document.querySelectorAll("[data-estimate-base]").forEach(function (el) {
      const over = elapsedFrom(el, "data-estimate-base", now) >
        parseFloat(el.getAttribute("data-typical"));
      const text = el.getAttribute(over ? "data-over" : "data-usual");
      if (el.textContent !== text) el.textContent = text;
    });
  }

  window.setInterval(tick, 1000);

  // --- bring the step list into view ------------------------------------------
  //
  // The card renders under Embed & search, at the foot of the rail, and on a
  // 1440 x 900 screen its steps sat at 868-989 px of a 900 px window: the
  // reader saw that a search had started and none of its steps (2026-12-17).
  // So the first time a running or queued card appears for a job, the rail
  // scrolls just far enough to show it whole. Once per job per page: after
  // that, where the rail sits is the reader's choice.

  const revealed = new Set();

  function reveal() {
    const card = document.querySelector(".job-card.is-active[data-job]");
    if (!card) return;
    const id = card.getAttribute("data-job");
    if (revealed.has(id)) return;
    revealed.add(id);
    const still = window.matchMedia &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    card.scrollIntoView({block: "nearest", behavior: still ? "auto" : "smooth"});
  }

  if (typeof MutationObserver === "function" && document.body) {
    new MutationObserver(reveal).observe(document.body, {childList: true, subtree: true});
  }

  // --- copy link ------------------------------------------------------------

  document.addEventListener("click", function (event) {
    const button = event.target.closest && event.target.closest("[data-copy-from]");
    if (!button) return;
    const field = document.getElementById(button.getAttribute("data-copy-from"));
    if (!field) return;
    const label = button.getAttribute("data-label") || button.textContent;
    button.setAttribute("data-label", label);

    function done(text) {
      button.textContent = text;
      window.clearTimeout(button._copyTimer);
      button._copyTimer = window.setTimeout(function () {
        button.textContent = label;
      }, 1600);
    }

    const text = field.textContent.trim();

    // Plain http (an internal server) has no clipboard API, so the link is
    // selected and copied the old way, or left selected for the reader.
    function fallback() {
      const range = document.createRange();
      range.selectNodeContents(field);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      let ok = false;
      try { ok = document.execCommand("copy"); } catch (e) { ok = false; }
      done(ok ? "Copied" : "Link selected");
    }

    if (navigator.clipboard && window.isSecureContext) {
      navigator.clipboard.writeText(text).then(function () {
        done("Copied");
      }, fallback);
    } else {
      fallback();
    }
  });
})();
