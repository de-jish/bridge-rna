/* Applying a study link (`/?study=OSD-104`, `/?q=<sample>`) to the picker.
 *
 * The server reads the address (`layout.linked_study`) and publishes its
 * answer to `study-link-store`; this file decides, at the instant of writing,
 * whether that answer still applies. `shown` is the study the picker held when
 * the address was read. If it holds another one now, the reader picked it while
 * the answer was on its way, and their choice stands.
 */
(function () {
  "use strict";

  window.dash_clientside = Object.assign({}, window.dash_clientside, {
    studyLink: {
      apply: function (link, current) {
        var noUpdate = window.dash_clientside.no_update;
        if (!link || link.shown !== current) return [noUpdate, noUpdate];
        return [link.study && link.study !== current ? link.study : noUpdate,
                link.note || ""];
      },
      // The note goes once a study is picked, and picking the default study
      // again later does not bring it back.
      dismiss: function (study, link, note) {
        var noUpdate = window.dash_clientside.no_update;
        return note && link && study !== link.study ? "" : noUpdate;
      },
    },
  });
})();
