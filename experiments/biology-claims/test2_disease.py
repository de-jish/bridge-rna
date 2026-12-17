"""Test 2: does Bridge RNA separate disease from healthy within a tissue?

Pre-registered in docs/biology-claims.md (commit 2c6ea52) before this ran.

    python test2_disease.py            # scan (both scorings) if not cached, then analyse
    python test2_disease.py --rescan   # redo the scans

Writes outputs/test2_strata.csv, outputs/test2_pooled.csv and outputs/test2_summary.json.
Neighbour lists are cached in .cache/ (git-ignored); they are about 2 MB.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

import common as C
import scan as SC
from bridge_rna import scoring as S
from bridge_rna import similarity

SEED_QUERIES = 20261210
SEED_NULL = 20261211
PER_CLASS = 200
PER_SERIES = 5
FETCH = 30
KEEP = 10
B = 1000
REPORT_MIN_Q, REPORT_MIN_SERIES = 20, 5
PASS_MIN_Q, PASS_MIN_SERIES = 50, 10
PASS_EXCESS = 0.10
PASS_P = 0.001
SCORINGS = (S.WHITENED, S.COSINE)
# Buckets that mix sample types (sorted cells, PBMC, whole blood); left out of
# the solid-organ result, which the public sentence rests on.
MIXED_TYPE_BUCKETS = ("Blood / immune", "Bone marrow")
VARIANTS = (("same tissue", True, False), ("same tissue, solid organs", True, True),
            ("any tissue", False, False))


# --- Queries ---------------------------------------------------------------------

def draw_queries(lab: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED_QUERIES)
    organ = (~lab.tissue.isin(C.NON_ORGAN)).to_numpy() & (lab.series.to_numpy() != "")
    tissue = lab.tissue.to_numpy(object)
    species = lab.species.to_numpy(object)
    series = lab.series.to_numpy(object)
    rows = []
    for fam in C.L.FAMILIES:
        dis, ctl = C.L.eligible(lab.family, lab.state, fam)
        for cls, mask in (("disease", dis), ("control", ctl)):
            idx = np.flatnonzero(mask & organ)
            keys = pd.Series(list(zip(tissue[idx], species[idx])), index=idx)
            for (t, sp), grp in keys.groupby(keys.values):
                pool = rng.permutation(grp.index.to_numpy())
                taken, per = [], {}
                for i in pool:
                    s = series[i]
                    if per.get(s, 0) >= PER_SERIES:
                        continue
                    per[s] = per.get(s, 0) + 1
                    taken.append(i)
                    if len(taken) == PER_CLASS:
                        break
                rows += [dict(row=int(i), family=fam, tissue=t, species=sp, cls=cls,
                              series=series[i]) for i in taken]
    return pd.DataFrame(rows)


# --- Scan ------------------------------------------------------------------------

def neighbours(scoring: str, qrows: np.ndarray, lab: pd.DataFrame, vecs, rescan: bool) -> np.ndarray:
    path = C.CACHE / f"test2_nbrs_{scoring}.npz"
    if path.exists() and not rescan:
        z = np.load(path)
        if np.array_equal(z["qrows"], qrows):
            return z["nbrs"]
    codes, _ = pd.factorize(lab.series)
    codes = codes.astype(np.int64)
    codes[lab.series.to_numpy() == ""] = -2          # an empty series never masks
    Q = np.asarray(vecs[qrows], dtype=np.float32)
    t0 = time.time()
    idx, _ = SC.batched(vecs, Q, FETCH, codes[qrows], codes, scoring)
    cos = SC.plain_cosine(vecs, Q, idx)
    same = (1.0 - cos) < similarity.IDENTICAL_PROFILE_DISTANCE
    nbrs = np.full((len(qrows), KEEP), -1, dtype=np.int64)
    short = 0
    for q in range(len(qrows)):
        keep = idx[q][~same[q]][:KEEP]
        nbrs[q, :len(keep)] = keep
        short += len(keep) < KEEP
    print(f"  {scoring}: {len(qrows):,} queries scanned in {time.time() - t0:.0f} s; "
          f"identical-profile drops {int(same.sum()):,}; queries short of {KEEP}: {short}", flush=True)
    np.savez_compressed(path, qrows=qrows, nbrs=nbrs, identical_dropped=int(same.sum()))
    return nbrs


# --- Statistic -------------------------------------------------------------------

class Family:
    """Everything one family's statistic and its nulls need, as integer arrays."""

    def __init__(self, fam: str, lab: pd.DataFrame, q: pd.DataFrame, nbr_of_row: dict,
                 within_tissue: bool, solid_only: bool = False):
        dis, ctl = C.L.eligible(lab.family, lab.state, fam)
        organ = (~lab.tissue.isin(C.NON_ORGAN)).to_numpy()
        elig = np.flatnonzero((dis | ctl) & organ)
        self.y = dis[elig].astype(np.int8)                         # observed labels
        pos = np.full(len(lab), -1, dtype=np.int64)
        pos[elig] = np.arange(len(elig))
        tis = lab.tissue.to_numpy(object)[elig]
        spc = lab.species.to_numpy(object)[elig]
        ser = lab.series.to_numpy(object)[elig]
        # Permutation strata: (tissue, species) within tissue; species alone for the naive control.
        perm_key = pd.Series([f"{a}|{b}" for a, b in zip(tis, spc)]) if within_tissue \
            else pd.Series(spc)
        self.perm_code = pd.factorize(perm_key)[0]
        unit = pd.factorize(pd.Series([f"{a}|{b}" for a, b in zip(self.perm_code, ser)]))[0]
        self.unit = unit
        self.unit_perm_code = np.zeros(unit.max() + 1, dtype=np.int64)
        self.unit_perm_code[unit] = self.perm_code
        stratum_key = pd.Series([f"{a}|{b}" for a, b in zip(tis, spc)])
        strat_codes, self.strata = pd.factorize(stratum_key)

        qq = q[q.family == fam]
        self.qpos = pos[qq.row.to_numpy()]
        assert (self.qpos >= 0).all()
        self.qstratum = strat_codes[self.qpos]
        self.qseries = qq.series.to_numpy(object)
        nb = np.stack([nbr_of_row[r] for r in qq.row.to_numpy()])
        npos = np.where(nb >= 0, pos[np.maximum(nb, 0)], -1)
        if within_tissue:
            # counted only if eligible and in the query's (tissue, species)
            ok = (npos >= 0) & (strat_codes[np.maximum(npos, 0)] == self.qstratum[:, None])
        else:
            ok = (npos >= 0) & (self.perm_code[np.maximum(npos, 0)]
                                == self.perm_code[self.qpos][:, None])
        self.npos = np.where(ok, npos, -1)
        self.counted = ok.sum(1)
        self.has = self.counted > 0
        if solid_only:
            self.has &= ~qq.tissue.isin(MIXED_TYPE_BUCKETS).to_numpy()
        self.nstrata = len(self.strata)

    def stat(self, y: np.ndarray, rows: np.ndarray | None = None):
        """Pooled Δ and per-stratum (Δ, P_DD, P_HD, nD, nC) for labels y."""
        sel = self.has if rows is None else rows
        npos = self.npos[sel]
        cnt = self.counted[sel]
        share = np.where(npos >= 0, y[np.maximum(npos, 0)], 0).sum(1) / cnt
        qy = y[self.qpos[sel]]
        st = self.qstratum[sel]
        k = self.nstrata
        nD = np.bincount(st, weights=qy, minlength=k)
        nC = np.bincount(st, weights=1 - qy, minlength=k)
        sD = np.bincount(st, weights=share * qy, minlength=k)
        sC = np.bincount(st, weights=share * (1 - qy), minlength=k)
        with np.errstate(invalid="ignore", divide="ignore"):
            pdd, phd = sD / nD, sC / nC
        delta = pdd - phd
        w = np.minimum(nD, nC)
        okk = w > 0
        pooled = float((delta[okk] * w[okk]).sum() / w[okk].sum()) if okk.any() else np.nan
        return pooled, delta, pdd, phd, nD, nC

    def perm_sample(self, rng) -> np.ndarray:
        """Null 1: shuffle labels within each permutation stratum."""
        order = np.lexsort((rng.random(len(self.y)), self.perm_code))
        y = np.empty_like(self.y)
        y[order] = self.y[np.lexsort((np.arange(len(self.y)), self.perm_code))]
        return y

    def perm_series(self, rng) -> np.ndarray:
        """Null 2: permute (series within stratum) disease fractions, then Bernoulli."""
        n_unit = self.unit.max() + 1
        frac = np.bincount(self.unit, weights=self.y, minlength=n_unit) / np.bincount(
            self.unit, minlength=n_unit)
        order = np.lexsort((rng.random(n_unit), self.unit_perm_code))
        base = np.lexsort((np.arange(n_unit), self.unit_perm_code))
        f2 = np.empty_like(frac)
        f2[order] = frac[base]
        return (rng.random(len(self.y)) < f2[self.unit]).astype(np.int8)


def analyse(fam: str, lab, q, nbr_of_row, variant: str, within: bool, solid: bool,
            rng) -> tuple[dict, pd.DataFrame]:
    F = Family(fam, lab, q, nbr_of_row, within, solid)
    obs, d, pdd, phd, nD, nC = F.stat(F.y)
    null1 = np.empty(B)
    null2 = np.empty(B)
    s1 = np.empty((B, F.nstrata))
    s2 = np.empty((B, F.nstrata))
    for b in range(B):
        null1[b], s1[b], *_ = F.stat(F.perm_sample(rng))
        null2[b], s2[b], *_ = F.stat(F.perm_series(rng))
    # Bootstrap over query series (observed labels).
    qs = F.qseries[F.has]
    useries, inv = np.unique(qs, return_inverse=True)
    boot = []
    has_idx = np.flatnonzero(F.has)
    for _ in range(B):
        # resample query series with replacement; a series drawn twice counts twice
        times = np.bincount(rng.integers(0, len(useries), len(useries)), minlength=len(useries))
        boot.append(_stat_rows(F, np.repeat(has_idx, times[inv])))
    qD = F.has & (F.y[F.qpos] == 1)
    qC = F.has & (F.y[F.qpos] == 0)
    p1 = (1 + (null1 >= obs).sum()) / (1 + B)
    p2 = (1 + (null2 >= obs).sum()) / (1 + B)
    pooled = dict(
        family=fam, neighbours=variant,
        delta=obs, balanced_agreement=0.5 + obs / 2,
        null1_mean=float(null1.mean()), null1_p999=float(np.quantile(null1, 0.999)), p_null1=p1,
        null2_mean=float(null2.mean()), null2_p999=float(np.quantile(null2, 0.999)), p_null2=p2,
        excess_over_null2=obs - float(null2.mean()),
        ci95_low=float(np.quantile(boot, 0.025)), ci95_high=float(np.quantile(boot, 0.975)),
        disease_queries=int(qD.sum()), control_queries=int(qC.sum()),
        disease_series=len(set(F.qseries[qD])), control_series=len(set(F.qseries[qC])),
        queries_without_counted_neighbour=int((~F.has).sum()),
        mean_counted_neighbours=float(F.counted[F.has].mean()),
        strata=int(((nD > 0) & (nC > 0)).sum()),
    )
    strata = []
    for s in range(F.nstrata):
        if nD[s] == 0 or nC[s] == 0:
            continue
        sel_q = F.has & (F.qstratum == s)
        ds = len(set(F.qseries[sel_q & (F.y[F.qpos] == 1)]))
        cs = len(set(F.qseries[sel_q & (F.y[F.qpos] == 0)]))
        tis, sp = F.strata[s].split("|")
        strata.append(dict(
            family=fam, neighbours=pooled["neighbours"], tissue=tis, species=sp,
            disease_queries=int(nD[s]), control_queries=int(nC[s]),
            disease_series=ds, control_series=cs, P_DD=pdd[s], P_HD=phd[s], delta=d[s],
            null1_mean=float(np.nanmean(s1[:, s])), null2_mean=float(np.nanmean(s2[:, s])),
            p_null1=(1 + np.nansum(s1[:, s] >= d[s])) / (1 + B),
            p_null2=(1 + np.nansum(s2[:, s] >= d[s])) / (1 + B),
            reportable=bool(nD[s] >= REPORT_MIN_Q and nC[s] >= REPORT_MIN_Q
                            and ds >= REPORT_MIN_SERIES and cs >= REPORT_MIN_SERIES)))
    pooled["passes"] = bool(
        p1 < PASS_P and p2 < PASS_P and pooled["excess_over_null2"] >= PASS_EXCESS
        and pooled["disease_queries"] >= PASS_MIN_Q and pooled["control_queries"] >= PASS_MIN_Q
        and pooled["disease_series"] >= PASS_MIN_SERIES
        and pooled["control_series"] >= PASS_MIN_SERIES) if within else None
    return pooled, pd.DataFrame(strata)


def _stat_rows(F: Family, rep: np.ndarray) -> float:
    """Pooled Δ over an explicit (possibly repeated) list of query rows."""
    npos = F.npos[rep]
    share = np.where(npos >= 0, F.y[np.maximum(npos, 0)], 0).sum(1) / F.counted[rep]
    qy = F.y[F.qpos[rep]]
    st = F.qstratum[rep]
    k = F.nstrata
    nD = np.bincount(st, weights=qy, minlength=k)
    nC = np.bincount(st, weights=1 - qy, minlength=k)
    with np.errstate(invalid="ignore", divide="ignore"):
        delta = (np.bincount(st, weights=share * qy, minlength=k) / nD
                 - np.bincount(st, weights=share * (1 - qy), minlength=k) / nC)
    w = np.minimum(nD, nC)
    ok = w > 0
    return float((delta[ok] * w[ok]).sum() / w[ok].sum())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rescan", action="store_true")
    args = ap.parse_args()
    C.check_disk()
    lab = C.corpus_labels()
    q = draw_queries(lab)
    qrows = np.unique(q.row.to_numpy())
    print(f"{len(q):,} (family, query) pairs over {len(qrows):,} distinct samples", flush=True)
    vecs = SC.load_index()
    print("identity check:", SC.identity_check(vecs), flush=True)
    pooled_rows, strata_frames, scan_info = [], [], {}
    for scoring in SCORINGS:
        nbrs = neighbours(scoring, qrows, lab, vecs, args.rescan)
        nbr_of_row = dict(zip(qrows.tolist(), nbrs))
        rng = np.random.default_rng(SEED_NULL)
        for fam in C.L.FAMILIES:
            for variant, within, solid in VARIANTS:
                t0 = time.time()
                pooled, strata = analyse(fam, lab, q, nbr_of_row, variant, within, solid, rng)
                pooled["scoring"] = scoring
                strata["scoring"] = scoring
                pooled_rows.append(pooled)
                strata_frames.append(strata)
                print(f"  {scoring:8s} {fam:17s} {pooled['neighbours']:11s} "
                      f"Δ={pooled['delta']:+.3f} null2={pooled['null2_mean']:+.3f} "
                      f"p1={pooled['p_null1']:.4f} p2={pooled['p_null2']:.4f} "
                      f"pass={pooled['passes']} ({time.time() - t0:.0f} s)", flush=True)
    P = pd.DataFrame(pooled_rows)
    St = pd.concat(strata_frames, ignore_index=True)
    P.to_csv(C.OUT / "test2_pooled.csv", index=False, float_format="%.4f")
    St.to_csv(C.OUT / "test2_strata.csv", index=False, float_format="%.4f")
    summary = dict(
        queries=int(len(q)), distinct_query_samples=int(len(qrows)), permutations=B,
        label_rules_version=C.L.VERSION,
        passes={f"{sc} / {v}": P[(P.scoring == sc) & (P.neighbours == v)]
                .set_index("family").passes.to_dict()
                for sc in SCORINGS for v, w, _ in VARIANTS if w},
    )
    (C.OUT / "test2_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
