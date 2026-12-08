"""The guided example: one spaceflight sample whose result is easy to read.

Offered under the empty match table before any search ("Or see an example").
It is a full-page link to `/?q=<sample>&k=<matches>&example=1`; the layout
moves the study and sample from `?q=`, `results_view.requested_k` sets the
match count from `?k=`, and `assets/example.js` presses the real Search button
once both are in place. Design: docs/onboarding-clarity.md.
"""
from __future__ import annotations

from urllib.parse import quote

# A mouse soleus from the Rodent Research flight arm of OSD-714: the cached
# path answers it in about half a second, every one of its top 30 matches is
# skeletal muscle, and its closest Earth series is a hindlimb-unloading study -
# an Earth model of the disuse spaceflight causes. That makes the result
# legible to someone who has never seen the tool.
EXAMPLE_SAMPLE = "OSD-714|DRS284033"
EXAMPLE_LABEL = "Mouse soleus muscle after spaceflight"
EXAMPLE_STUDY = "OSD-714"
# Enough rows for Shared terms to describe, and still one page of the table.
EXAMPLE_MATCHES = 30


def example_href() -> str:
    """The full-page link that opens the example and runs its search.

    A plain link, not `dcc.Link`: a client-side change of `url.search` only
    moves the study dropdown when the study differs, so from a page already on
    OSD-714 the sample would never be set. A page load publishes `url.search`
    once `dcc.Location` mounts, which `callbacks.study_from_query_string`,
    `update_sample_options` and `results_view.requested_k` all answer.
    """
    return f"/?q={quote(EXAMPLE_SAMPLE, safe='')}&k={EXAMPLE_MATCHES}&example=1"
