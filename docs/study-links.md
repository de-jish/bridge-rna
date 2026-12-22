# Study links

Built 2026-12-22 at Joshua's request: a page about one OSDR study should be able to link straight to this tool with that study already loaded.

## The link

`https://<server>/?study=OSD-104`, one per study, for all 94 studies in the picker.
It opens the Retrieve view with that study picked and its first searchable sample selected, ready to search.

| Link | Result |
| --- | --- |
| `/?study=OSD-104` | opens on OSD-104 |
| `/?study=osd-104`, `OSDR-104`, `104` | the same study |
| `/?study=OSD-99999` | the default study, with a note under the picker naming OSD-99999 as not in this tool |
| `/?study=GLDS-638` | the same kind of note |
| `/?study=OSD-462` | opens on OSD-462, whose preview says none of its samples can be searched |

## Decisions

- **A parameter, not a path like `/study/OSD-104`.**
  `/?q=<sample>`, `/?job=<id>` and `/?example=1` already work this way, and the router never has to repaint a route that is on screen.
- **A link that cannot be followed says so.**
  Another site may link every OSDR study, and most are not in this tool. Opening on a different study without a word would show the reader data they did not ask for.
  The note sits under the picker, the control it qualifies, and goes away when a study is picked.
- **A GLDS number is refused.**
  It differs from the OSD number for 20 of the 94 studies (OSD-714 is GLDS-638), so reading one as the other would open the wrong study.
- **The search does not run by itself.**
  A study has many samples, and which one to search with is the reader's choice.
- **The first-visit tour does not open over a linked study**, the rule the guided example's link already had. It still opens on a later ordinary visit.
- **`q` wins over `study`** when both name something, because a sample is the more specific request.

- **The reader's own pick always stands.**
  A link sets the picker once. An upload job adding `job=` to the address is not a new link, and a study picked while a slow connection is still answering is not overwritten.

## How it works

`layout.linked_study(search)` is the only reader of `study`, and returns the study or the sentence explaining why there is none.

- **Page load and live navigation:** `callbacks.read_study_link` answers when `dcc.Location` publishes the query string, into `study-link-store`. A page load needs this, because Dash fetches the layout from `/_dash-layout` without the page's query string.
  `assets/study-link.js` then applies the answer in the browser, only if the picker still holds the study it held when the address was read.
- **Mounting from the map:** the router passes the query string to `layout.build_view(search)`. Before this, going to the map and pressing Back reset the picker to OSD-100, for `?q=` links too.
- **Search right after a study change:** the sample and cohort lists arrive a moment after the study. Pressing Search in that gap used to search the previous study's sample; it now says the study was still loading. This predates links and applied to changing the study by hand.

## Review

Codex reviewed the first version, which wrote the picker straight from the server, and raised six defects and three test gaps.
All were accepted. The three it ranked highest were Back to a bad link leaving another study up without a note, a late answer overwriting a manual pick, and Search using the previous study's sample.
The second version is the store and browser gate described above.

## Checks

`tests/test_app.py` covers every study's link, the accepted spellings and the refusals.
`tests/e2e_study_link_check.py` (20 checks, about a minute) covers the browser: opening, searching, reloading, map and Back, slow connections, bad links and the first-visit tour.
