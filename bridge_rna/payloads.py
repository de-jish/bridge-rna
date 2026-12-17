"""The pieces of a hits-store payload that do not need Dash.

A result is built in two kinds of process: a Gunicorn worker answering a
search, and the detached runner that finishes an upload job
(`bridge_rna.upload_jobs`). The runner must not import `callbacks`, which pulls
in Dash and loads the OSDR catalog at import time, so the helpers both need
live here and `callbacks` imports them back under the same names.
"""

from __future__ import annotations

from functools import lru_cache

import pandas as pd

from . import scoring as S
from .neighborhoods import evidence_unavailable_reason, marker_payload, unavailable_payload
from .retrieval import COHORT_MODE, UPLOAD_MODE, _archs4_sample_count
from .util import _format_count, _safe_str

#: A banner phrase key, not a retrieval mode: the payload's `mode` stays
#: UPLOAD_MODE, because everything downstream reads an uploaded result the
#: same way whether its vector was computed now or reused.
UPLOAD_REUSED = "uploaded-reused"


@lru_cache(maxsize=1)
def _archs4_count() -> int:
    return _archs4_sample_count()


def _evidence_payload(frame: pd.DataFrame | None, label: str = "", *,
                      mode: str = "") -> dict:
    """Whether the map can explore this retrieval's matches, and their label.

    `frame` is None for a path that cannot locate its matches on the map. The
    rows themselves are the stored hits; see `neighborhoods`.
    """
    if frame is None:
        return unavailable_payload(evidence_unavailable_reason(mode))
    return marker_payload(label)


def _retrieval_phrase(mode: str) -> str:
    """The clause the status banner uses to name the path that answered.

    Kept in one place so the dropdown path and the uploaded path describe
    themselves consistently, and so a new path names itself here rather than in a
    callback body. The invariant is that the interface always says which ran.
    """
    return {
        "cached": "from the precomputed OSDR embedding, scored against all "
                  f"{_format_count(_archs4_count())} ARCHS4 samples",
        "precomputed": "from a supplied query-embedding table",
        "demo": "by embedding the counts matrix from scratch",
        UPLOAD_MODE: "by embedding the uploaded counts matrix live, scored against "
                     f"all {_format_count(_archs4_count())} ARCHS4 samples",
        # An upload job whose file and column were embedded by an earlier job
        # from this browser: same vector, so it is named, not re-described.
        UPLOAD_REUSED: "from this file's embedding, saved by an earlier search of "
                       f"the same file, scored against all "
                       f"{_format_count(_archs4_count())} ARCHS4 samples",
        COHORT_MODE: "from the pooled mean of the cohort's precomputed "
                     "embeddings, scored against all "
                     f"{_format_count(_archs4_count())} ARCHS4 samples",
    }.get(mode, mode)


def _scoring_fields(effective: str) -> dict[str, str]:
    """What the payload records about the scoring that actually ran.

    Recorded per result, never read from the Matching control afterwards:
    switching the control must not relabel a result already on screen, and a
    result saved before whitening existed carries no tag and stays plain cosine.
    """
    return {"scoring": effective,
            "scoring_id": S.transform_id() if effective == S.WHITENED else ""}


def _scoring_note(requested: str, effective: str) -> str:
    """The banner's clause about ranking, so the interface says what ran."""
    if effective == S.WHITENED:
        return " Ranked by whitened similarity."
    if requested == S.WHITENED:
        return (" Ranked by plain cosine: whitening needs the precomputed "
                "embedding, which this path does not use.")
    return ""


def _uploaded_query_series(filename: str, column: str) -> pd.Series:
    """A minimal query row standing in for an uploaded sample.

    An uploaded sample is not in `samples_df`, so the figure and inspector need a
    query identity synthesized from the file. OSDR spaceflight data is Mus
    musculus - which `_build_query_details` already hardcodes - and the finer
    biology fields are genuinely unknown, so they are left blank rather than
    guessed.
    """
    return pd.Series({
        "sample_id": f"UPLOAD|{filename}::{column}",
        "sample_name": column or filename,
        "study_id": "Uploaded file",
        "tissue": "",
        "condition": "",
        "strain": "",
        "sex": "",
        "duration": "",
    })


def _query_dict(query: pd.Series) -> dict[str, str]:
    """A JSON-safe, NaN-free view of a query row for the hits-store payload."""
    return {str(k): _safe_str(v) for k, v in query.to_dict().items()}
