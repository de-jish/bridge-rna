"""Test 2 diagnostic, added after the results were read (not pre-registered).

Excluding the query's own GEO series does not exclude sibling series: a
SuperSeries' SubSeries and a lab's consecutive deposits usually carry
adjacent GSE numbers.  This recomputes the within-tissue result with every
neighbour whose GSE number is within WINDOW of the query's also dropped
(not replaced), using the cached neighbour lists, with null 2 at B = 200.

    python test2_siblings.py      # writes outputs/test2_siblings.csv
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

import common as C
import test2_disease as T2
from bridge_rna import scoring as S

WINDOW = 50
B = 200


def gse_number(series: np.ndarray) -> np.ndarray:
    out = np.full(len(series), -10**9, dtype=np.int64)
    for i, s in enumerate(series):
        m = re.fullmatch(r"GSE(\d+)", s)
        if m:
            out[i] = int(m.group(1))
    return out


def main() -> int:
    lab = C.corpus_labels()
    q = T2.draw_queries(lab)
    qrows = np.unique(q.row.to_numpy())
    num = gse_number(lab.series.to_numpy(object))
    rows = []
    for scoring in T2.SCORINGS:
        z = np.load(C.CACHE / f"test2_nbrs_{scoring}.npz")
        assert np.array_equal(z["qrows"], qrows)
        nbrs = z["nbrs"].copy()
        qn = num[qrows][:, None]
        nn = np.where(nbrs >= 0, num[np.maximum(nbrs, 0)], -10**9)
        near = (np.abs(nn - qn) <= WINDOW) & (qn > 0)
        dropped = float(near[nbrs >= 0].mean())
        nbrs[near] = -1
        nbr_of_row = dict(zip(qrows.tolist(), nbrs))
        rng = np.random.default_rng(T2.SEED_NULL)
        for variant, within, solid in T2.VARIANTS[:2]:
            for fam in C.L.FAMILIES:
                F = T2.Family(fam, lab, q, nbr_of_row, within, solid)
                obs = F.stat(F.y)[0]
                null2 = np.array([F.stat(F.perm_series(rng))[0] for _ in range(B)])
                rows.append(dict(scoring=scoring, variant=variant, family=fam,
                                 window=WINDOW, neighbour_share_dropped=dropped,
                                 delta=obs, null2_mean=null2.mean(),
                                 excess_over_null2=obs - null2.mean(),
                                 p_null2=(1 + (null2 >= obs).sum()) / (1 + B),
                                 disease_queries=int((F.has & (F.y[F.qpos] == 1)).sum()),
                                 control_queries=int((F.has & (F.y[F.qpos] == 0)).sum())))
                print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(C.OUT / "test2_siblings.csv", index=False, float_format="%.4f")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
