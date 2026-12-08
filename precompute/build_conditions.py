#!/usr/bin/env python3
"""Label every ARCHS4 sample's disease state and write the results view's table.

    .venv/bin/python precompute/build_conditions.py

Reads `cache/archs4_metadata.parquet` (fetch_archs4_meta.py) and the point
identity table, applies `bridge_rna.conditions.label_fields` (the audited
keyword rules of docs/biology-claims.md) to each sample's title, source name and
characteristics, and writes two files:

- `cache/archs4_conditions.parquet`: one int8 code per ARCHS4 row, in memmap
  row order, so a hit's `archs4_index` is its row;
- `cache/archs4_conditions_rates.parquet`: per (tissue, species), the share of
  samples with each code, which is what "expected" is computed from.

A few minutes on the full corpus, no network. It checks itself and exits
non-zero on failure. Design: docs/onboarding-clarity.md.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from bridge_rna import conditions as C  # noqa: E402
from manifold import paths  # noqa: E402


def species_of(n: int) -> np.ndarray:
    """The species string a hit carries (retrieval._annotate_from_cache's rule).

    Reads the point identity table and refuses one whose first `n` rows are
    not ARCHS4 rows 0..n-1 in order, or that holds a different number of
    ARCHS4 rows than the metadata: a positional join onto anything else
    would give GEO samples the wrong species and every rate a wrong baseline.
    """
    pm = pd.read_parquet(paths.POINTS_META_PARQUET, columns=["dataset", "src_index", "species_id"])
    archs4 = int((pm["dataset"] == 0).sum())
    if archs4 != n:
        raise SystemExit(f"[conditions] metadata has {n:,} rows but the index has {archs4:,} "
                         "ARCHS4 samples; a partial metadata build (--limit) cannot be a "
                         "baseline. Rerun precompute/fetch_archs4_meta.py without --limit.")
    head = pm.iloc[:n]
    if not ((head["dataset"].to_numpy() == 0).all()
            and np.array_equal(head["src_index"].to_numpy(), np.arange(n))):
        raise SystemExit("[conditions] the point table's first rows are not ARCHS4 rows "
                         "0..n-1 in order")
    return np.where(head["species_id"].to_numpy() == 0, "Homo sapiens", "Mus musculus")


def check(codes: np.ndarray, rates: pd.DataFrame, n: int) -> list[str]:
    problems = []
    if len(codes) != n:
        problems.append(f"{len(codes):,} codes for {n:,} rows")
    if codes.min() < 0 or codes.max() >= len(C.LABEL_CODES):
        problems.append("a code is out of range")
    sums = rates.groupby(["tissue", "species"])["rate"].sum()
    if (sums > 1 + 1e-9).any():
        problems.append("a (tissue, species) rate sum exceeds 1")
    if n >= 100_000:  # the fixture corpus is too small for these
        for c in range(1, len(C.LABEL_CODES)):
            if not (codes == c).any():
                problems.append(f"no sample labelled {C.LABEL_CODES[c]}")
    return problems


def main() -> int:
    source = paths.ARCHS4_METADATA_PARQUET
    if not source.exists():
        print(f"[conditions] {source} is missing. Run precompute/fetch_archs4_meta.py first.",
              file=sys.stderr)
        return 1
    started = time.time()
    meta = pd.read_parquet(source, columns=["global_index", "title", "source_name",
                                            "characteristics", "tissue"])
    meta = meta.sort_values("global_index").reset_index(drop=True)
    n = len(meta)
    if not np.array_equal(meta["global_index"].to_numpy(), np.arange(n)):
        print("[conditions] metadata rows are not the index rows 0..n-1", file=sys.stderr)
        return 1
    codes = np.zeros(n, dtype=np.int8)
    for i, (t, s, ch) in enumerate(zip(meta["title"], meta["source_name"],
                                       meta["characteristics"])):
        fam, state, _ = C.label_fields(t, s, ch)
        codes[i] = C.code_for(fam, state)
        if i and i % 100_000 == 0:
            print(f"[conditions] {i:,} of {n:,} labelled", flush=True)
    frame = pd.DataFrame({
        "tissue": meta["tissue"].fillna("Unknown").astype(str).to_numpy(),
        "species": species_of(n), "code": codes,
    })
    size = frame.groupby(["tissue", "species"]).size().rename("n")
    rates = (frame[frame.code > 0].groupby(["tissue", "species", "code"]).size()
             .rename("count").reset_index().join(size, on=["tissue", "species"]))
    rates["rate"] = rates["count"] / rates["n"]
    problems = check(codes, rates, n)
    if problems:
        for p in problems:
            print(f"[conditions] FAIL {p}", file=sys.stderr)
        return 1
    paths.ARCHS4_CONDITIONS_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"code": codes}).to_parquet(paths.ARCHS4_CONDITIONS_PARQUET, index=False)
    rates.to_parquet(paths.ARCHS4_CONDITION_RATES_PARQUET, index=False)
    shares = {C.LABEL_CODES[c] or "none": int((codes == c).sum()) for c in range(len(C.LABEL_CODES))}
    print(f"[conditions] wrote {n:,} labels in {time.time() - started:.0f} s: {shares}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
