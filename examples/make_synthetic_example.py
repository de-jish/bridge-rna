"""Write examples/synthetic_upload_example.csv, a small made-up counts file.

Nothing in it is a real measurement. It takes the 2,000 most expressed genes of
the OSD-100 eye example beside it, and for three invented samples draws each
gene's count from a negative binomial around the mean of the two real columns,
with one sample's photoreceptor-heavy genes nudged down so the three are not
copies of one another. Seeded, so rerunning it rewrites the same file.

    .venv/bin/python examples/make_synthetic_example.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "osdr_upload_example.csv"
OUT = HERE / "synthetic_upload_example.csv"
GENES = 2_000
DISPERSION = 0.08  # biological-replicate scale for bulk RNA-seq


def main() -> None:
    real = pd.read_csv(SOURCE, index_col=0)
    mean = real.mean(axis=1)
    mean = mean[mean > 0].sort_values(ascending=False).head(GENES)
    rng = np.random.default_rng(20261217)
    out = {}
    for name in ("synthetic_eye_A", "synthetic_eye_B", "synthetic_eye_C"):
        mu = mean.to_numpy() * rng.lognormal(0.0, 0.15, size=len(mean))
        if name.endswith("C"):
            mu[: GENES // 20] *= 0.6  # the very top genes, damped in one sample
        n = 1.0 / DISPERSION
        out[name] = rng.negative_binomial(n, n / (n + mu))
    frame = pd.DataFrame(out, index=mean.index)
    frame.index.name = "gene_id"
    frame.sort_index().to_csv(OUT)
    print(f"wrote {OUT.name}: {len(frame):,} genes x {frame.shape[1]} samples")


if __name__ == "__main__":
    main()
