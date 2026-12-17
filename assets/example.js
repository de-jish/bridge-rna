/* The guided example: press the real Search button once the address's sample
 * and match count are in place.
 *
 * `bridge_rna.example.example_href` links to `/?q=<sample>&k=30&example=1`.
 * The sample dropdown and the match count are each set from the address by
 * their own server callbacks, in either order, so `runExample` waits until
 * both hold what the address asks for. It then waits for Search to be enabled
 * rather than spend its one attempt on a disabled button, presses it - the
 * reader's own path through `run_search` - and drops `example=1` from the
 * address so a reload does not search again.
 */
(function () {
  "use strict";

  var ran = false;
  var PRESS_LIMIT_MS = 20000;

  function pressSearchWhenReady(params) {
    var started = Date.now();
    var timer = window.setInterval(function () {
      var button = document.getElementById("search-button");
      if (button && !button.disabled) {
        window.clearInterval(timer);
        button.click();
        params.delete("example");
        var rest = params.toString();
        try {
          window.history.replaceState(window.history.state, "",
            window.location.pathname + (rest ? "?" + rest : ""));
        } catch (e) { /* the address keeps example=1 */ }
        return;
      }
      if (Date.now() - started > PRESS_LIMIT_MS) {
        window.clearInterval(timer);
        ran = false;  // a later dropdown update may try again
      }
    }, 100);
  }

  window.dash_clientside = Object.assign({}, window.dash_clientside, {
    example: {
      runExample: function (sample, k, search) {
        var noUpdate = window.dash_clientside.no_update;
        var params = new URLSearchParams(search || "");
        if (ran || params.get("example") !== "1") return noUpdate;
        if (!sample || sample !== params.get("q")) return noUpdate;
        // A whole-number k is set by the server (results_view.requested_k,
        // the same clamp); until the box holds it, wait. Anything else is
        // ignored there, so it is ignored here.
        var wanted = (params.get("k") || "").trim();
        if (/^[0-9]+$/.test(wanted) &&
            Number(k) !== Math.max(3, Math.min(1000, parseInt(wanted, 10)))) {
          return noUpdate;
        }
        ran = true;
        pressSearchWhenReady(params);
        return sample;
      },
    },
  });
})();
