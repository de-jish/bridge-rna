/* The welcome card: opening once on a first visit, its four ways in, and the
 * guided example.
 *
 * `bridge_rna.welcome.build_welcome` renders one closed native <dialog> on
 * the shell, and no callback touches it. This file opens it from the header's
 * "Getting started" (delegated, because the header is rebuilt on every route
 * change) and, once, by itself on a first visit.
 *
 * First visit: this is the rule the tour followed until the card replaced it
 * as the first thing a new reader sees. It opens after the page has actually
 * drawn - the boot skeleton gone and, on the map, the first figure in place -
 * gives up quietly if the page is not ready within a bounded wait or the
 * reader starts using the page first, and records the visit only once it has
 * really opened. A blocked localStorage means it never opens by itself, which
 * is the safe failure. Nor does it open in an automated browser
 * (`navigator.webdriver`): every browser suite starts from a fresh profile,
 * and a modal would make the page it drives inert.
 *
 * The tour is opened by `assets/guide.js`, which listens for any
 * `[data-guide-open]`; the card's "Take the full tour" carries that
 * attribute, and this file only closes the card behind it.
 *
 * The guided example is a full-page link to `/?q=<sample>&k=30&example=1`.
 * The `runExample` clientside callback presses the real Search button once
 * the sample dropdown holds that sample and the match count that k, then
 * drops `example=1` from the address so a reload does not search again.
 */
(function () {
  "use strict";

  var SEEN = "bridge-rna-welcome-seen";
  var READY_POLL_MS = 250;
  var READY_LIMIT_MS = 30000;
  var MOUNT_LIMIT_MS = 15000;

  function dialog() { return document.getElementById("welcome"); }

  function onMap() {
    return window.location.pathname.replace(/[/]+$/, "").endsWith("/map");
  }

  function open() {
    var d = dialog();
    if (!d || d.open) return false;
    try { d.showModal(); } catch (e) { return false; }
    var first = d.querySelector(".welcome-entry.is-primary");
    if (first) first.focus();
    return true;
  }

  function close() {
    var d = dialog();
    if (d && d.open) d.close();
  }

  // Client-side navigation through the header's own links, so the shell and
  // its stores survive; a plain assignment is the fallback.
  function go(path) {
    var link = document.querySelector('.app-nav a[href="' + path + '"]');
    if (link) link.click();
    else window.location.assign(path);
  }

  // Wait for an element the next view will mount, then act on it.
  function whenMounted(selector, act) {
    var started = Date.now();
    var timer = window.setInterval(function () {
      var el = document.querySelector(selector);
      if (el) { window.clearInterval(timer); act(el); return; }
      if (Date.now() - started > MOUNT_LIMIT_MS) window.clearInterval(timer);
    }, 100);
  }

  function focusStudy() {
    whenMounted("#study-dropdown", function (el) {
      var target = el.querySelector("input, [tabindex], button") || el;
      target.focus();
      el.scrollIntoView({ block: "nearest" });
    });
  }

  var actions = {
    search: function () {
      if (onMap()) go("/");
      focusStudy();
    },
    upload: function () {
      if (onMap()) go("/");
      whenMounted("#mode-tab-upload", function (tab) {
        if (tab.getAttribute("aria-selected") !== "true") tab.click();
        tab.focus();
      });
    },
    map: function () {
      if (!onMap()) go("/map");
    },
  };

  document.addEventListener("click", function (event) {
    var target = event.target;
    if (!(target instanceof Element)) return;
    if (target.closest("[data-welcome-open]")) {
      cancelAutoOpen();
      open();
      return;
    }
    var d = dialog();
    if (!d || !d.open || !d.contains(target)) return;
    // A click on the backdrop lands on the dialog element itself.
    if (target === d || target.closest(".welcome-close")) { close(); return; }
    // guide.js opens the tour from the same click; the card steps aside.
    if (target.closest("[data-guide-open]")) { close(); return; }
    var entry = target.closest("[data-welcome-action]");
    if (entry) {
      close();
      var act = actions[entry.getAttribute("data-welcome-action")];
      if (act) act();
      return;
    }
    // The example is a link: let it load, with the card out of the way.
    if (target.closest('[data-welcome-entry="example"]')) close();
  });

  // `close` fires for Esc, the close button, an entry and the backdrop alike.
  // Focus goes back to the header button, unless the tour has just taken it
  // or an entry is moving it somewhere on purpose.
  document.addEventListener("close", function (event) {
    if (event.target !== dialog()) return;
    var guide = document.getElementById("guide");
    if (guide && guide.open) return;
    window.setTimeout(function () {
      var active = document.activeElement;
      if (active && active !== document.body) return;
      var opener = document.querySelector("[data-welcome-open]");
      if (opener) opener.focus({ preventScroll: true });
    }, 0);
  }, true);

  // --- The guided example -----------------------------------------------------

  var exampleRan = false;

  window.dash_clientside = Object.assign({}, window.dash_clientside, {
    welcome: {
      runExample: function (sample, k, search) {
        var noUpdate = window.dash_clientside.no_update;
        var params = new URLSearchParams(search || "");
        if (exampleRan || params.get("example") !== "1") return noUpdate;
        if (!sample || sample !== params.get("q")) return noUpdate;
        // The server clamps k; a box that has not caught up yet holds 5.
        var wanted = params.get("k");
        if (wanted !== null && Number(k) !== Math.max(3, Math.min(1000, Math.round(Number(wanted))))) {
          return noUpdate;
        }
        exampleRan = true;
        params.delete("example");
        var rest = params.toString();
        try {
          window.history.replaceState(window.history.state, "",
            window.location.pathname + (rest ? "?" + rest : ""));
        } catch (e) { /* the address keeps example=1; exampleRan still holds */ }
        // After this callback returns, so the dropdown's own update has landed.
        window.setTimeout(function () {
          var button = document.getElementById("search-button");
          if (button && !button.disabled) button.click();
        }, 0);
        return sample;
      },
    },
  });

  // --- First visit ------------------------------------------------------------

  var pending = null;

  function seen() {
    try { return window.localStorage.getItem(SEEN) !== null; }
    catch (e) { return true; }
  }

  function remember() {
    try { window.localStorage.setItem(SEEN, new Date().toISOString()); }
    catch (e) { /* nothing to remember with; it will not open by itself */ }
  }

  function pageReady() {
    if (!dialog() || document.querySelector("._dash-loading")) return false;
    if (!onMap()) return !!document.getElementById("results-panel");
    var skeleton = document.getElementById("map-skeleton");
    if (skeleton) return skeleton.classList.contains("is-done");
    // No skeleton yet is not "no map": Dash can drop its loading node a beat
    // before the view mounts. Only the explanation the shell draws when this
    // machine has no map cache counts as ready without a figure.
    return !!document.getElementById("map-unavailable");
  }

  function cancelAutoOpen() {
    if (pending === null) return;
    window.clearInterval(pending);
    pending = null;
    document.removeEventListener("pointerdown", cancelAutoOpen, true);
    document.removeEventListener("keydown", cancelAutoOpen, true);
  }

  function scheduleAutoOpen() {
    // Someone arriving on the example link already chose what to do.
    if (new URLSearchParams(window.location.search).get("example") === "1") {
      remember();
      return;
    }
    if (seen() || navigator.webdriver) return;
    var started = Date.now();
    document.addEventListener("pointerdown", cancelAutoOpen, true);
    document.addEventListener("keydown", cancelAutoOpen, true);
    pending = window.setInterval(function () {
      if (Date.now() - started > READY_LIMIT_MS) { cancelAutoOpen(); return; }
      if (!pageReady()) return;
      cancelAutoOpen();
      if (open()) remember();
    }, READY_POLL_MS);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", scheduleAutoOpen);
  } else {
    scheduleAutoOpen();
  }
})();
