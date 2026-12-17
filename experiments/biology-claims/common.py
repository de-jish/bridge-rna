"""Shared loading for the biology-claims experiments.

Everything here reads the app's own artifacts through the app's own modules,
so the experiments see exactly the corpus, tissue vocabulary and species
labels the app serves.  Nothing here writes outside this folder.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = HERE / "outputs"
CACHE = HERE / ".cache"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import labels as L  # noqa: E402

# Tissue buckets that are not organs: the within-tissue disease test only
# compares samples inside an organ bucket.
NON_ORGAN = frozenset({"Tumor / cancer", "Cell line", "Cultured cells", "Other",
                       "Unknown", "Reference RNA", "Embryo / stem cell"})

MIN_FREE_GB = 5.0


def check_disk(min_gb: float = MIN_FREE_GB) -> float:
    """Abort when the data volume has less than ``min_gb`` free."""
    free = shutil.disk_usage("/System/Volumes/Data").free / 1e9
    if free < min_gb:
        raise SystemExit(f"only {free:.1f} GB free on /System/Volumes/Data; stopping (< {min_gb} GB)")
    return free


def archs4_meta() -> pd.DataFrame:
    from manifold import paths

    return pd.read_parquet(paths.ARCHS4_METADATA_PARQUET)


def corpus_labels(refresh: bool = False) -> pd.DataFrame:
    """One row per ARCHS4 sample: family, state, rule, tissue, species, series.

    Cached in ``.cache/`` (git-ignored) keyed by the label rules' VERSION.
    """
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"labels_v{L.VERSION}.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    from manifold import data

    meta = archs4_meta()
    lab = L.label_frame(meta)
    n = len(meta)
    species = np.asarray(data.species_labels())[:n]
    lab["tissue"] = meta["tissue"].fillna("Unknown").astype(str).to_numpy()
    lab["species"] = species
    lab["series"] = meta["series_id"].fillna("").astype(str).to_numpy()
    lab.to_parquet(path)
    return lab
