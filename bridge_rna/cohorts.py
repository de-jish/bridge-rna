"""What a cohort is, and the geometry of pooling one.

A spaceflight study does not have one sample; it has an experimental group.
This module is the only place that knows how those groups are defined, how a
group becomes one query vector, and how much to trust the result.

It deliberately depends on **no embedding index and no memmap**. Cohort
membership is metadata grouping, and the estimator is 512-d arithmetic over
vectors the caller supplies, so everything here is testable against the fixture
corpus on a machine that has neither the 963 MB ARCHS4 memmap nor the model
checkpoint. `retrieval.run_cohort_retrieval` is the seam where the two meet.

The evidence behind every constant and every design decision is in
`docs/design-notes.md#cohort-pooling` (measured) and `docs/design-notes.md#cohort-retrieval` (built).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from .util import _safe_str


# --- The facets a cohort can be defined by -----------------------------------


@dataclass(frozen=True)
class Facet:
    """One column a cohort can be grouped by."""

    key: str            # column in cache/osdr_metadata.parquet
    label: str          # what the chip says
    default: bool       # ticked when the view opens
    pinned: bool = False  # cannot be unticked, and why
    reason: str = ""      # the hover text explaining a pinned facet
    shown: bool = True    # whether the Group by row offers it as a chip


# Order is the order the facets appear in a cohort's id and label. Study first
# because it is pinned, then organ, then the arm.
#
# **Spaceflight arm is the one choice the Group by row offers.** Until
# 2026-10-22 Tissue was a chip as well, grouping by OSDR's raw tissue value,
# and Joshua removed it after measuring what it bought: Study + Tissue made 83
# cohorts against 70 for Study alone, so the chip mostly split left from right
# retina, heart from right ventricle, and gastrocnemius from quadriceps.
#
# Removing it outright would have pooled different tissues into one query in
# two studies: OSD-457's 96 animals per arm span nine tissues, and OSD-164 pairs
# liver with spleen. The mean of a liver and a brain embedding resembles no real
# sample, so its matches would answer no question. So `organ` stays in every
# definition, pinned and not shown: it is OSDR's own tissue value, except for
# the pairs in `SAME_ORGAN`, which were measured to be interchangeable. The
# label names the raw tissues a cohort holds, so "Left retina + Right retina"
# says what was merged.
#
# The registry was larger before. An earlier build offered six more columns
# from the same table - sex, strain, genotype, habitat, mission duration, diet -
# and every one of them made the cohort *smaller*. Size is the thing the
# measured stability curve is a function of (0.34 at k=2 against 0.86 at
# k>=15), so a finer definition trades away the exact quantity the feature
# exists to buy, and it does so for a contrast the two-arm comparison already
# answers more directly. The six are recorded in
# `docs/design-notes.md#cohort-retrieval` rather than left on the rail; adding
# one back is one line here, and nothing else in the app hard-codes a facet.
FACETS: tuple[Facet, ...] = (
    Facet("study", "Study", default=True, pinned=True,
          reason="Pooling across studies would average across the strongest "
                 "batch boundary in the corpus. Random samples from one study "
                 "already reach 0.9805 mean pairwise cosine against 0.9933 for "
                 "a real cohort, so same-study membership supplies 84% of a "
                 "cohort's coherence on its own."),
    Facet("organ", "Organ", default=True, pinned=True, shown=False,
          reason="Different tissues never pool: the mean of two tissues' "
                 "embeddings resembles no real sample."),
    Facet("spaceflight", "Spaceflight arm", default=True),
)

FACETS_BY_KEY: dict[str, Facet] = {f.key: f for f in FACETS}
PINNED_FACETS: tuple[str, ...] = tuple(f.key for f in FACETS if f.pinned)
DEFAULT_FACETS: tuple[str, ...] = tuple(f.key for f in FACETS if f.default)
#: The facets the Group by row draws a chip for.
CHIP_FACETS: tuple[Facet, ...] = tuple(f for f in FACETS if f.shown)


def normalize_facets(keys: list[str] | tuple[str, ...] | None) -> tuple[str, ...]:
    """The facet set actually used, in registry order, with the pinned ones in.

    Callers get their selection from a checklist, which can arrive empty, in an
    arbitrary order, or carrying a key that no longer exists. All three would
    otherwise change what a cohort *is* without saying so, so the set is
    canonicalized here rather than trusted.
    """
    chosen = {k for k in (keys or ()) if k in FACETS_BY_KEY}
    chosen.update(PINNED_FACETS)
    return tuple(f.key for f in FACETS if f.key in chosen)


# --- Low N ------------------------------------------------------------------

# Two samples is the smallest thing that can be pooled at all; one is a sample
# wearing a cohort's name, and it is offered by the Sample mode already.
MIN_COHORT_SIZE = 2

# Set by measurement, not by taste. `precompute/validate_cohorts.py` scores
# leave-one-out top-5 stability against cohort size over all 212 cohorts on the
# real corpus, and k >= 5 is the first size bucket to reach 0.70. Below it a
# cohort is still searchable and still far better than one sample - it is
# flagged, never hidden or blocked.
#
# This is a statement about *size*, and it is made in the one place where size
# is the only thing known: the cohort picker, before any search has run. It is
# not used to predict or display result stability in the application.
#
# Measured 2026-08-05 over all 212 cohorts, and again on 2026-10-22 over the
# 204 the current definition produces: the knee is still 5. Rerun with:
#   .venv/bin/python precompute/validate_cohorts.py --stability
LOW_N_THRESHOLD = 5

TIER_SINGLETON = "singleton"    # k < MIN_COHORT_SIZE: nothing to pool
TIER_LOW_N = "low_n"            # pooled, but below the measured stability knee
TIER_OK = "ok"


def size_tier(k: int) -> str:
    if k < MIN_COHORT_SIZE:
        return TIER_SINGLETON
    return TIER_LOW_N if k < LOW_N_THRESHOLD else TIER_OK


# Retained for the offline corpus validation's size/stability curve.
# The application no longer computes or displays result-stability diagnostics.
STABILITY_FLOOR = 0.70

# --- The estimator ----------------------------------------------------------


def cohort_query_vector(rows: np.ndarray) -> np.ndarray:
    """Spherical (von Mises-Fisher) mean of a cohort's cached embeddings.

    Each member is L2-normalized *before* averaging, so the pooled ranking is an
    unweighted mean of the members' own cosine scores: one animal, one vote.

    Averaging the raw vectors instead would weight each member by its L2 norm,
    and invariant 2 establishes that the norm is a transcriptome-*concentration*
    axis spanning 3.9x across the corpus rather than a nuisance scale. The most
    concentrated transcriptomes would therefore cast the loudest votes, for no
    stated reason. Within a real cohort the spread is only 1.09x and the two
    estimators agree to a median cosine of 0.9999994, so this changes almost
    nothing today; it is done because it is the maximum-likelihood estimate of
    a vMF mean direction, and because it stays correct if a cohort ever spans
    tissues, where the 3.9x spread is real.
    """
    embeddings = np.asarray(rows, dtype=np.float32)
    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError("cohort_query_vector needs a (k, d) array with k >= 1.")
    # Every member scaled to length 1, so each animal gets one equal vote.
    members = _unit_rows(embeddings)
    # The group's average, taken across its members.
    pooled = members.mean(axis=0)
    norm = float(np.linalg.norm(pooled))
    if norm <= 0.0:
        # k vectors that cancel exactly. Physically impossible for real
        # embeddings, whose pairwise cosine within a cohort is 0.9933, but a
        # zero query vector would score every ARCHS4 sample identically and the
        # result would look like a ranking. Refuse instead.
        raise ValueError(
            "The pooled vector is zero: these members cancel out and have no "
            "mean direction.")
    return (pooled / norm).astype(np.float32)


def _unit_rows(arr: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)


def top_k_agreement(a, b) -> float:
    """Jaccard overlap of two hit lists: how much of one survives in the other.

    Jaccard rather than the overlap fraction because it is what
    `precompute/validate_cohorts.py` has always measured, so a number on screen
    and a number from the corpus-scale gate are the same statistic, and because
    the two-arm comparison banner already reports a Jaccard overlap. One
    vocabulary for "how much do two hit lists share", in both places it appears.
    """
    sa = {int(x) for x in np.asarray(a).reshape(-1).tolist()}
    sb = {int(x) for x in np.asarray(b).reshape(-1).tolist()}
    union = len(sa | sb)
    return len(sa & sb) / union if union else 0.0


# Per-member embedding agreement remains available when choosing exclusions.
# It is distinct from the retired result-removal stability diagnostic.


def leave_one_out_cosines(rows: np.ndarray) -> np.ndarray:
    """Each member's cosine to the centroid of *the others*.

    The leave-one-out reference is the point. Scoring a member against the full
    centroid lets an outlier pull the reference towards itself and hide inside
    it, which is exactly the sample the statistic exists to surface.

    A two-member cohort degenerates to "each member's cosine to the other",
    which is the same number twice, and that is the correct answer rather than a
    special case: with two samples there is no majority to deviate from.
    """
    arr = np.asarray(rows, dtype=np.float32)
    k = arr.shape[0]
    if k < 2:
        return np.ones(k, dtype=np.float32)
    u = _unit_rows(arr)
    total = u.sum(axis=0)
    others = (total - u) / (k - 1)
    others = others / np.maximum(np.linalg.norm(others, axis=1, keepdims=True), 1e-12)
    return np.einsum("ij,ij->i", u, others).astype(np.float32)


# How far below its cohort a member has to sit before it is called out. Members
# of one cohort agree at a median pairwise cosine of 0.998, so a fixed absolute
# cutoff would either flag everything or nothing depending on the study. This
# is relative to the cohort's own spread: more than three median-absolute
# deviations below the median leave-one-out cosine, with a floor so a cohort
# that happens to be extraordinarily tight does not flag an ordinary member.
OUTLIER_MAD_MULTIPLE = 3.0
OUTLIER_MIN_GAP = 0.002


def outlier_flags(loo: np.ndarray) -> np.ndarray:
    """Which members sit far enough below the rest to be worth a second look.

    Flagged, never dropped. The app shows the member with its number and lets
    the user exclude it, which is the same treatment the sample picker gives an
    unretrievable sample: shown, with the reason, rather than silently hidden.
    """
    arr = np.asarray(loo, dtype=np.float64).reshape(-1)
    if arr.size < 3:
        # With two members the statistic is one number twice, so "below the
        # others" has no meaning and any flag would be an artifact.
        return np.zeros(arr.size, dtype=bool)
    median = float(np.median(arr))
    mad = float(np.median(np.abs(arr - median)))
    gap = max(OUTLIER_MAD_MULTIPLE * mad, OUTLIER_MIN_GAP)
    return arr < (median - gap)


# --- Cohorts over the OSDR metadata -----------------------------------------


UNKNOWN_VALUES = {"", "nan", "none", "na", "n/a", "unknown", "<na>"}


def _tidy(value: Any) -> str:
    """Unwrap ISA-Tab unit annotations, e.g. "37 {day}" -> "37 day"."""
    return re.sub(r"\s*\{([^}]*)\}", r" \1", _safe_str(value)).strip()


def facet_value(row: pd.Series, key: str) -> str:
    v = _tidy(row.get(key))
    return "Unknown" if v.lower() in UNKNOWN_VALUES else v


@dataclass(frozen=True)
class Cohort:
    """One experimental group, and everything the interface says about it."""

    cohort_id: str            # stable, encodes the facet values that define it
    study: str
    facets: tuple[str, ...]   # the definition that produced it
    values: dict[str, str]    # facet key -> value
    members: tuple[str, ...]  # sample_key / sample_id, in metadata order
    # The raw OSDR tissue values among the members, alphabetically. Organ is
    # what defines the cohort; these are what the label prints, so a merged
    # cohort says what it merged rather than only the organ's name.
    tissues: tuple[str, ...] = ()

    @property
    def size(self) -> int:
        return len(self.members)

    @property
    def tier(self) -> str:
        return size_tier(self.size)

    @property
    def label(self) -> str:
        """Human name: the facet values that are not the study, joined.

        The study is dropped because a cohort is only ever listed inside its own
        study's picker, so repeating it in every row is noise. When the study is
        the *only* facet, the whole study is the cohort and it says so.
        """
        parts = [self.tissue_label if k == "organ" else self.values[k]
                 for k in self.facets if k != "study"]
        return " · ".join(parts) if parts else "Whole study"

    @property
    def tissue_label(self) -> str:
        """The tissues this cohort pools, by OSDR's own names."""
        return " + ".join(self.tissues) or self.values.get("organ", "")

    def describe(self) -> str:
        """The one-line sentence the status banner and the query node use."""
        return f"{self.study} · {self.label}"


def _cohort_id(study: str, facets: tuple[str, ...], values: dict[str, str]) -> str:
    return "COHORT|" + "|".join(f"{k}={values[k]}" for k in facets)


@lru_cache(maxsize=1)
def cohort_metadata() -> pd.DataFrame:
    """The 2,108 OSDR samples that have a cached embedding, with their facets.

    This is `cache/osdr_metadata.parquet` rather than the OSDR TSV the sample
    picker reads, and the difference is deliberate. Only a sample with a cached
    vector can be pooled at all, and this table is exactly that set, so a cohort
    can never list a member it cannot pool. Its `sample_key` is the same string
    the retrieval calls `sample_id`, which is the join the whole app is built
    on. It also carries every column the map's color-by registry resolves, so a
    facet can be added back here without a new artifact.

    Returns an empty frame rather than raising when the cache is absent, which
    is the state a fresh clone starts in. Cohort mode then reports that it needs
    the cache instead of failing.
    """
    try:
        from manifold import data as mdata

        df = mdata.osdr_metadata()
    except Exception:
        return pd.DataFrame(columns=["sample_key", "tissue", *FACETS_BY_KEY])
    if df is None or df.empty:
        return pd.DataFrame(columns=["sample_key", "tissue", *FACETS_BY_KEY])
    return with_organ(df.reset_index(drop=True))


# OSDR tissue values that name one organ and pool as one, keyed by the
# lowercased value. Every other value is its own organ, so a value nobody has
# measured can never be merged by accident.
#
# Each pair was measured on 2026-10-22 inside the studies that carry both: the
# mean cosine *between* the two tissues sits inside the range *within* each, so
# pooling them changes what the query resembles by nothing a reader could see.
#   left / right retina        OSD-194, OSD-397   between 0.989-0.998
#   heart / right ventricle    OSD-580            between 0.997-0.999
#   gastrocnemius / quadriceps OSD-401            between 0.9994-0.9995
#
# The shared tissue vocabulary (`manifold.tissue`) was tried first and is too
# coarse for this. It puts temporal bone with mandible and brown fat with white,
# and those measured 0.85-0.88 and 0.96 between against 0.98-0.999 within: the
# bone pair is as far apart as liver and cerebrum (0.877). OSD-164's liver and
# spleen measured 0.87-0.91. None of them pools.
SAME_ORGAN: dict[str, str] = {
    "left retina": "Retina",
    "right retina": "Retina",
    "heart": "Heart",
    "heart right ventricle": "Heart",
    "gastrocnemius": "Gastrocnemius and quadriceps",
    "quadriceps femoris": "Gastrocnemius and quadriceps",
}


def organ_of(tissue: Any) -> str:
    """The organ a raw OSDR tissue value pools under: itself, unless measured."""
    value = _tidy(tissue)
    if value.lower() in UNKNOWN_VALUES:
        return "Unknown"
    return SAME_ORGAN.get(value.lower(), value)


def with_organ(df: pd.DataFrame) -> pd.DataFrame:
    """`df` with an `organ` column derived from its raw `tissue`.

    A frame that already has the column, or has no tissue to derive it from, is
    returned unchanged.
    """
    if "organ" in df.columns or "tissue" not in df.columns:
        return df
    out = df.copy()
    out["organ"] = [organ_of(t) for t in out["tissue"]]
    return out


def cohorts_available() -> bool:
    """Whether cohort mode can offer anything on this machine."""
    df = cohort_metadata()
    return not df.empty and "sample_key" in df.columns


def _alphabetical(values) -> tuple[str, ...]:
    # Alphabetical rather than by count, so every arm of one study prints its
    # merged tissues in the same order and the picker's rows line up.
    return tuple(sorted(values, key=lambda value: (value.lower(), value)))


def build_cohorts(facets: tuple[str, ...] | list[str] | None = None,
                  study: str | None = None,
                  metadata: pd.DataFrame | None = None) -> list[Cohort]:
    """Every cohort the given definition produces, largest first.

    Restricting to one `study` is a filter on the output rather than a different
    grouping: study is a pinned facet, so a cohort never spans two studies and
    filtering afterwards cannot merge or split anything.
    """
    keys = normalize_facets(facets if facets is not None else DEFAULT_FACETS)
    df = cohort_metadata() if metadata is None else with_organ(metadata)
    if df.empty or "sample_key" not in df.columns:
        return []

    missing = [k for k in keys if k not in df.columns]
    if missing:
        # A facet the shipped metadata does not carry would silently group every
        # sample under one value and quietly widen every cohort.
        keys = tuple(k for k in keys if k in df.columns)
        if not keys:
            return []

    if study is not None:
        df = df[df["study"].astype(str) == _safe_str(study)]
        if df.empty:
            return []

    buckets: dict[tuple[str, ...], list[str]] = {}
    bucket_values: dict[tuple[str, ...], dict[str, str]] = {}
    bucket_tissues: dict[tuple[str, ...], set[str]] = {}
    has_tissue = "tissue" in df.columns
    for _, row in df.iterrows():
        values = {k: facet_value(row, k) for k in keys}
        signature = tuple(values[k] for k in keys)
        buckets.setdefault(signature, []).append(_safe_str(row["sample_key"]))
        bucket_values.setdefault(signature, values)
        if has_tissue:
            bucket_tissues.setdefault(signature, set()).add(facet_value(row, "tissue"))

    out = [
        Cohort(
            cohort_id=_cohort_id(bucket_values[sig].get("study", ""), keys,
                                 bucket_values[sig]),
            study=bucket_values[sig].get("study", ""),
            facets=keys,
            values=bucket_values[sig],
            members=tuple(members),
            tissues=_alphabetical(bucket_tissues.get(sig, {})),
        )
        for sig, members in buckets.items()
    ]
    # Largest first, then alphabetically, so the picker opens on the cohort with
    # the most evidence behind it rather than on whichever row came first.
    out.sort(key=lambda c: (-c.size, c.label))
    return out


def find_cohort(cohort_id: str, facets: tuple[str, ...] | list[str] | None = None,
                metadata: pd.DataFrame | None = None) -> Cohort | None:
    """Re-resolve a cohort from its id, since the id encodes its definition.

    The store round-trips an id rather than a member list, so a cohort selected
    before a facet change cannot be searched under a definition that no longer
    produces it.
    """
    wanted = _safe_str(cohort_id)
    if not wanted:
        return None
    for c in build_cohorts(facets=facets, metadata=metadata):
        if c.cohort_id == wanted:
            return c
    return None


def sibling_cohorts(cohort: Cohort, metadata: pd.DataFrame | None = None) -> list[Cohort]:
    """The cohorts this one can be compared against: same study, one facet apart.

    "One facet apart" is what makes a comparison interpretable. The flight and
    ground arms of one study's liver differ in exactly the arm, so the overlap
    between their two hit sets is about the arm. Two cohorts differing in both
    organ and arm would produce a number nobody can attribute.

    The facet they differ in must be one the user can choose, which today means
    the arm. Two organs of one study are not offered as a comparison: organ is
    pinned so that organs never pool, not so that they can be contrasted.
    """
    others = build_cohorts(facets=cohort.facets, study=cohort.study,
                           metadata=metadata)
    out = []
    for other in others:
        if other.cohort_id == cohort.cohort_id or other.size < MIN_COHORT_SIZE:
            continue
        differing = [k for k in cohort.facets
                     if other.values.get(k) != cohort.values.get(k)]
        if len(differing) == 1 and differing[0] not in PINNED_FACETS:
            out.append(other)
    return out


def contrast_facet(a: Cohort, b: Cohort) -> str:
    """The one facet two sibling cohorts differ in, for labelling a comparison."""
    differing = [k for k in a.facets if a.values.get(k) != b.values.get(k)]
    return differing[0] if len(differing) == 1 else ""


# --- What the interface needs to know about a selected cohort ----------------


@dataclass(frozen=True)
class CohortGeometry:
    """The measured facts about a pooled cohort, ready to render."""

    members: tuple[str, ...]
    loo_cosines: tuple[float, ...]
    outliers: tuple[bool, ...]

    @property
    def size(self) -> int:
        return len(self.members)

    @property
    def tier(self) -> str:
        return size_tier(self.size)


def cohort_geometry(members: list[str] | tuple[str, ...],
                    vectors: np.ndarray) -> CohortGeometry:
    """Bundle the per-cohort statistics from its members' cached vectors."""
    loo = leave_one_out_cosines(vectors)
    return CohortGeometry(
        members=tuple(members),
        loo_cosines=tuple(float(x) for x in loo),
        outliers=tuple(bool(x) for x in outlier_flags(loo)),
    )
