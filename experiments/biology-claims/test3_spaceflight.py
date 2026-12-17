"""Test 3: does spaceflight find known Earth biology?

Pre-registered in docs/biology-claims.md (commit 2c6ea52) before this ran.

    python test3_spaceflight.py            # build queries, scan if not cached, analyse step 1
    python test3_spaceflight.py --rescan   # redo the scans

Writes outputs/test3_pairs.csv, outputs/test3_combined.csv, outputs/test3_blocks.csv,
outputs/test3_specificity.csv, outputs/test3_guards.csv and outputs/test3_summary.json.
Hit lists (about 190 MB per scoring) are cached in .cache/ (git-ignored).
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import time
from collections import defaultdict

import numpy as np
import pandas as pd

import common as C
import scan as SC
import terms as T
from bridge_rna import cohorts as CO
from bridge_rna import digest
from bridge_rna import retrieval as R
from bridge_rna import scoring as S
from bridge_rna import similarity

SEED = 20261212
B = 200
FETCH = 1500
KS = (100, 1000)
MC = 10_000
N_RANDOM_WORDS = 200
SCORINGS = (S.WHITENED, S.COSINE)
# primary: OSDR copies (by accession) and spaceflight-worded series excluded.
# keep_spaceflight: only OSDR copies excluded.
# keep_spaceflight_prereg: only the pre-registered 1e-6 rule, which excludes nothing.
EXCLUSIONS = ("primary", "keep_spaceflight", "keep_spaceflight_prereg")
CONFOUNDED = {"OSD-288", "OSD-289"}        # C57BL/6J flight against C57BL/6CR ground
TERM_NAMES = tuple(T.TERM_SETS)

MUSCLE_STUDIES = {"OSD-99", "OSD-101", "OSD-103", "OSD-104", "OSD-105", "OSD-419",
                  "OSD-576", "OSD-665", "OSD-666", "OSD-770", "OSD-326", "OSD-401", "OSD-714"}
BONE_PAIRS = {("OSD-457", "Mandible"), ("OSD-457", "Temporal Bone"), ("OSD-690", "Bone Marrow")}
EXCLUDED_ORGANS = {"Cells"}


# --- Pairs and animals ---------------------------------------------------------------

def pairs_from_cohorts() -> list[dict]:
    by = defaultdict(dict)
    for c in CO.build_cohorts():
        by[(c.values["study"], c.values["organ"])][c.values["spaceflight"]] = c
    out = []
    for (study, organ), arms in sorted(by.items()):
        if "Space Flight" not in arms or "Ground Control" not in arms or organ in EXCLUDED_ORGANS:
            continue
        groups = ["all"] + ([] if study in CONFOUNDED else ["all_unconfounded"])
        if study in MUSCLE_STUDIES:
            groups.append("muscle")
        if (study, organ) in BONE_PAIRS:
            groups.append("bone")
        out.append(dict(pair=f"{study}|{organ}", study=study, organ=organ, groups=groups,
                        flight=list(arms["Space Flight"].members),
                        ground=list(arms["Ground Control"].members)))
    return out


# Animal keys.  A key names one animal across every study of its mission;
# a sample whose name gives none is its own animal.
_RULES = [
    (re.compile(r"^RR23_.*_([FG]\d+)(?:_techrep\d+)?$"), lambda m, n: f"RR23:{m.group(1)}"),
    (re.compile(r"^RRRM2_.*_([FG][OY]\d+)$"), lambda m, n: f"RRRM2:{m.group(1)}"),
    (re.compile(r"^RRRM1_.*_([FG][LI]\d+)$"), lambda m, n: f"RRRM1:{m.group(1)}"),
    (re.compile(r"^RR8_.*_([FG][IL]\d+)$"), lambda m, n: f"RR8:{m.group(1)}"),
    (re.compile(r"^RR9_.*_([FG]\d+)$"), lambda m, n: f"RR9:{m.group(1)}"),
    (re.compile(r"^RR10_.*_(WT|KO)_([FG]\d+)$"), lambda m, n: f"RR10:{m.group(1)}:{m.group(2)}"),
    (re.compile(r"^RR3_.*_([FG]\d+)$"), lambda m, n: f"RR3:{m.group(1)}"),
    (re.compile(r"^Mmus_BAL-TAL_.*_([FG]\d+)$"), lambda m, n: f"RR3:{m.group(1)}"),
    (re.compile(r"^(?:RR1_|Mmus_C57-6J_).*_(M\d+)$"), lambda m, n: f"RR1:{m.group(1)}"),
    (re.compile(r"^Mmus_C57-6T_.*_(ISS-T|LAR)_Rep\d+_([FG]\d+)$"),
     lambda m, n: f"RR6:{m.group(1)}:{m.group(2)}"),
    (re.compile(r"^Mmus_(C3H-HeJ|C57-6J)_.*_(\d+days)_Rep\d+_([FG]\d+)$"),
     lambda m, n: f"C3H-BION:{m.group(1)}:{m.group(2)}:{m.group(3)}"),
    (re.compile(r"^Mmus_C57-6J_.*_(1G|uG)_(JC|JCwFOS)_Rep\d+_([FG]\d+)$"),
     lambda m, n: f"MHU-JC:{m.group(1)}:{m.group(2)}:{m.group(3)}"),
]


def animal_key(sample_key: str) -> str:
    study, name = sample_key.split("|", 1)
    for rx, make in _RULES:
        m = rx.match(name)
        if m:
            return make(m, name)
    tok = re.search(r"_([FG]\d+)(?:_techrep\d+)?$", name)
    if tok:
        return f"{study}:{tok.group(1)}"
    return f"{study}:{name}"


def build_blocks(pairs: list[dict]) -> list[dict]:
    """Connected components of pairs that share an animal, each with its permutations."""
    for p in pairs:
        fk = {s: animal_key(s) for s in p["flight"]}
        gk = {s: animal_key(s) for s in p["ground"]}
        if set(fk.values()) & set(gk.values()):          # a token in both arms: no animals
            fk = {s: s for s in p["flight"]}
            gk = {s: s for s in p["ground"]}
            p["animal_fallback"] = True
        else:
            p["animal_fallback"] = False
        p["fkeys"], p["gkeys"] = fk, gk
        p["animals_f"] = sorted(set(fk.values()))
        p["animals_g"] = sorted(set(gk.values()))
    # union-find over pairs sharing any animal key
    parent = list(range(len(pairs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner = {}
    for i, p in enumerate(pairs):
        for a in p["animals_f"] + p["animals_g"]:
            if a in owner:
                parent[find(i)] = find(owner[a])
            else:
                owner[a] = i
    comps = defaultdict(list)
    for i in range(len(pairs)):
        comps[find(i)].append(i)
    rng = np.random.default_rng(SEED)
    blocks = []
    for bi, members in enumerate(sorted(comps.values(), key=lambda m: pairs[m[0]]["pair"])):
        flight_animals = sorted({a for i in members for a in pairs[i]["animals_f"]})
        ground_animals = sorted({a for i in members for a in pairs[i]["animals_g"]})
        conflict = set(flight_animals) & set(ground_animals)
        assert not conflict, f"animal in both arms across studies: {sorted(conflict)[:5]}"
        U = flight_animals + ground_animals
        observed = {i: frozenset(pairs[i]["animals_f"]) for i in members}
        draws: list[dict] = []
        if len(members) == 1:
            i = members[0]
            alls = pairs[i]["animals_f"] + pairs[i]["animals_g"]
            nf = len(pairs[i]["animals_f"])
            total = math.comb(len(alls), nf)
        else:
            total = None
        if total is not None and total <= B:
            enumerated, rule = True, "all labelings"
            for comb in itertools.combinations(alls, nf):
                draws.append({i: frozenset(comb)})
        else:
            # Shared-priority permutation: one random priority per animal; every
            # study takes its own top-n animals as flight.  Each study's arm sizes
            # are exact and its margin is a uniform random labeling, and an animal
            # shared by several studies carries the same priority into each.
            enumerated, rule = False, "shared priority" if len(members) > 1 else "random labelings"
            for _ in range(B):
                pr = dict(zip(U, rng.random(len(U))))
                d = {}
                for i in members:
                    alls = pairs[i]["animals_f"] + pairs[i]["animals_g"]
                    nf = len(pairs[i]["animals_f"])
                    d[i] = frozenset(sorted(alls, key=lambda a: -pr[a])[:nf])
                draws.append(d)
        blocks.append(dict(block=bi, pairs=members, animals=len(U), flight_animals=len(flight_animals),
                           labelings=total if total is not None else "", enumerated=enumerated,
                           rule=rule, draws=draws, observed=observed))
        for i in members:
            pairs[i]["block"] = bi
    return blocks


# --- Queries -------------------------------------------------------------------------

def pooled(members: list[str]) -> np.ndarray:
    rows, missing = R.cached_query_vectors(members)
    assert not missing, missing
    return CO.cohort_query_vector(rows)


def build_queries(pairs, blocks) -> tuple[np.ndarray, pd.DataFrame]:
    vecs, index = [], []
    for pi, p in enumerate(pairs):
        blk = blocks[p["block"]]
        keymap = {**p["fkeys"], **p["gkeys"]}
        samples = p["flight"] + p["ground"]
        labelings = [("obs", blk["observed"])] + [(b, f) for b, f in enumerate(blk["draws"])]
        for b, draw in labelings:
            fset = draw[pi]
            fl = [s for s in samples if keymap[s] in fset]
            gr = [s for s in samples if keymap[s] not in fset]
            for arm, mem in (("flight", fl), ("ground", gr)):
                vecs.append(pooled(mem))
                index.append(dict(pair=p["pair"], draw=b, arm=arm, n=len(mem)))
    return np.asarray(vecs, dtype=np.float32), pd.DataFrame(index)


# --- Corpus annotations -----------------------------------------------------------------

def corpus_annotations(vecs) -> dict:
    path = C.CACHE / "test3_corpus.npz"
    if path.exists():
        z = np.load(path, allow_pickle=False)
        return {k: z[k] for k in z.files}
    meta = C.archs4_meta()
    text = [T.text_of(a, b, c) for a, b, c in zip(meta.title, meta.source_name, meta.characteristics)]
    match = np.zeros((len(text), len(TERM_NAMES)), dtype=bool)
    for j, name in enumerate(TERM_NAMES):
        rx = T.TERM_SETS[name]
        match[:, j] = [bool(rx.search(t)) for t in text]
    sf = np.array([bool(T.SPACEFLIGHT.search(t)) for t in text])
    ser = meta.series_id.fillna("").astype(str).to_numpy()
    key = np.where(ser == "", meta.geo_accession.astype(str).to_numpy(), ser)
    series_code = pd.factorize(key)[0].astype(np.int64)
    sf_series = np.zeros(series_code.max() + 1, dtype=bool)
    sf_series[series_code[sf]] = True
    # OSDR data deposited in GEO: ARCHS4 rows within 1e-6 of any OSDR vector.
    emb = R._cached_osdr_embeddings()
    osdr = np.asarray(emb[0], dtype=np.float32)
    idx, _ = SC.masked_topk(vecs, osdr, 5, None, None, S.COSINE)
    cos = SC.plain_cosine(vecs, osdr, idx)
    ident_rows = np.unique(idx[(1 - cos) < similarity.IDENTICAL_PROFILE_DISTANCE])
    osdr_series_1e6 = np.zeros_like(sf_series)
    osdr_series_1e6[series_code[ident_rows]] = True
    # Correction: OSDR samples deposited in GEO, found by accession.
    names = [k.split("|", 1)[1] for k in emb[1]]
    gsm = pd.Series(np.arange(len(meta)), index=meta.geo_accession.astype(str).to_numpy())
    acc_rows = np.array(sorted({int(gsm[n]) for n in names if n in gsm.index}), dtype=np.int64)
    osdr_series = osdr_series_1e6.copy()
    osdr_series[series_code[acc_rows]] = True
    out = dict(match=match, series_code=series_code, sf_series=sf_series,
               osdr_series=osdr_series, osdr_series_1e6=osdr_series_1e6,
               osdr_identical_rows=ident_rows, osdr_accession_rows=acc_rows)
    np.savez_compressed(path, **out)
    return out


def hits(scoring: str, Q: np.ndarray, vecs, rescan: bool) -> np.ndarray:
    path = C.CACHE / f"test3_hits_{scoring}.npy"
    qpath = C.CACHE / "test3_queries.npy"
    if path.exists() and qpath.exists() and not rescan and np.array_equal(np.load(qpath), Q):
        return np.load(path)
    t0 = time.time()
    idx, _ = SC.batched(vecs, Q, FETCH, None, None, scoring, batch=3000)
    idx = idx.astype(np.int32)
    np.save(path, idx)
    np.save(qpath, Q)
    print(f"  {scoring}: {len(Q):,} queries x {FETCH} in {time.time() - t0:.0f} s", flush=True)
    return idx


# --- Statistic ---------------------------------------------------------------------------

def _kept(hit_rows: np.ndarray, ann: dict, excl: str) -> np.ndarray:
    """Hit rows in rank order after the series exclusions."""
    sc = ann["series_code"][hit_rows]
    if excl == "keep_spaceflight_prereg":
        return hit_rows[~ann["osdr_series_1e6"][sc]]
    bad = ann["osdr_series"][sc]
    if excl == "primary":
        bad = bad | ann["sf_series"][sc]
    return hit_rows[~bad]


def arm_shares(hit_rows: np.ndarray, ann: dict, excl: str) -> tuple[np.ndarray, dict]:
    """shares[k_i, term_j] and the kept rows for one arm."""
    kept = _kept(hit_rows, ann, excl)
    out = np.full((len(KS), len(TERM_NAMES)), np.nan)
    short = len(kept) < max(KS)
    for i, k in enumerate(KS):
        r = kept[:k]
        s = ann["series_code"][r]
        u, inv = np.unique(s, return_inverse=True)
        m = ann["match"][r]
        any_m = np.zeros((len(u), m.shape[1]), dtype=bool)
        np.logical_or.at(any_m, inv, m)
        out[i] = any_m.mean(0)
    return out, dict(kept=len(kept), short=short)


SHORT_ARMS: dict = {}


def shares_table(index: pd.DataFrame, H: np.ndarray, ann: dict, excl: str,
                 tag: str = "") -> np.ndarray:
    res = np.empty((len(index), len(KS), len(TERM_NAMES)))
    short = 0
    for q in range(len(index)):
        res[q], info = arm_shares(H[q], ann, excl)
        short += info["short"]
    SHORT_ARMS[f"{tag}{excl}"] = int(short)
    return res


def holm(ps: list[float]) -> list[float]:
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj.tolist()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rescan", action="store_true")
    ap.add_argument("--plan", action="store_true", help="print the permutation blocks and stop")
    args = ap.parse_args()
    C.check_disk()
    pairs = pairs_from_cohorts()
    blocks = build_blocks(pairs)
    print(f"{len(pairs)} pairs in {len(blocks)} permutation blocks", flush=True)
    if args.plan:
        for b in blocks:
            print(f"  block {b['block']:2d}: {len(b['pairs'])} pairs, {b['animals']} animals "
                  f"({b['flight_animals']} flight), labelings {b['labelings']}, "
                  f"{len(b['draws'])} draws, {b['rule']}: "
                  + ", ".join(pairs[i]['pair'] + ('*' if pairs[i]['animal_fallback'] else '')
                              for i in b['pairs']))
        return 0
    vecs = SC.load_index()
    print("identity check:", SC.identity_check(vecs), flush=True)
    Q, index = build_queries(pairs, blocks)
    print(f"{len(Q):,} pooled queries", flush=True)
    ann = corpus_annotations(vecs)
    pair_pos = {p["pair"]: i for i, p in enumerate(pairs)}
    rng = np.random.default_rng(SEED + 1)

    block_rows = []
    for b in blocks:
        block_rows.append(dict(block=b["block"], pairs=";".join(pairs[i]["pair"] for i in b["pairs"]),
                               animals=b["animals"], flight_animals=b["flight_animals"],
                               labelings=b["labelings"], enumerated=b["enumerated"],
                               rule=b["rule"], permutations=len(b["draws"])))
    pd.DataFrame(block_rows).to_csv(C.OUT / "test3_blocks.csv", index=False)

    pair_rows, comb_rows, guard_rows, overlap_rows = [], [], [], []
    obs_shares = {}
    for scoring in SCORINGS:
        C.check_disk()
        H = hits(scoring, Q, vecs, args.rescan)
        for p in pairs:                                            # descriptive overlap
            sel = (index.pair == p["pair"]) & (index.draw == "obs")
            fq = index.index[sel & (index.arm == "flight")][0]
            gq = index.index[sel & (index.arm == "ground")][0]
            row = dict(scoring=scoring, pair=p["pair"], groups=";".join(p["groups"]),
                       flight_n=len(p["flight"]), ground_n=len(p["ground"]))
            for excl in EXCLUSIONS:
                kf = _kept(H[fq], ann, excl)
                kg = _kept(H[gq], ann, excl)
                for k in KS:
                    a_, b_ = set(kf[:k].tolist()), set(kg[:k].tolist())
                    row[f"jaccard_{excl}_k{k}"] = len(a_ & b_) / len(a_ | b_)
            overlap_rows.append(row)
        for excl in EXCLUSIONS:
            sh = shares_table(index, H, ann, excl, tag=f"{scoring}/")   # (nq, k, term)
            obs_shares[(scoring, excl)] = sh
            # per pair: observed stat and null stats (aligned with the block's draws)
            stat_obs = {}
            stat_null = {}
            for p in pairs:
                sel = index.pair == p["pair"]
                sub = index[sel]
                s = sh[sel.to_numpy()]
                f_obs = s[((sub.draw == "obs") & (sub.arm == "flight")).to_numpy()][0]
                g_obs = s[((sub.draw == "obs") & (sub.arm == "ground")).to_numpy()][0]
                nd = len(blocks[p["block"]]["draws"])
                fn = np.stack([s[((sub.draw == d) & (sub.arm == "flight")).to_numpy()][0]
                               for d in range(nd)])
                gn = np.stack([s[((sub.draw == d) & (sub.arm == "ground")).to_numpy()][0]
                               for d in range(nd)])
                stat_obs[p["pair"]] = f_obs - g_obs
                stat_null[p["pair"]] = fn - gn
                for ki, k in enumerate(KS):
                    for ti, t in enumerate(TERM_NAMES):
                        o = stat_obs[p["pair"]][ki, ti]
                        nul = stat_null[p["pair"]][:, ki, ti]
                        pair_rows.append(dict(
                            scoring=scoring, exclusion=excl, pair=p["pair"], k=k, term=t,
                            groups=";".join(p["groups"]), flight_share=f_obs[ki, ti],
                            ground_share=g_obs[ki, ti], stat=o, null_mean=float(nul.mean()),
                            p=(1 + (nul >= o).sum()) / (1 + len(nul)),
                            permutations=len(nul)))
            # combined per group and term set
            for group, tsets in {**T.GROUP_SETS, "all_unconfounded": ("radiation",)}.items():
                gpairs = [p for p in pairs if group in p["groups"]]
                by_block = defaultdict(list)
                for p in gpairs:
                    by_block[p["block"]].append(p["pair"])
                for t in tsets:
                    ti = TERM_NAMES.index(t)
                    for ki, k in enumerate(KS):
                        obs_blocks = [np.mean([stat_obs[x][ki, ti] for x in ps])
                                      for ps in by_block.values()]
                        observed = float(np.mean(obs_blocks))
                        null_blocks = [np.mean([stat_null[x][:, ki, ti] for x in ps], axis=0)
                                       for ps in by_block.values()]
                        draws = np.stack([nb[rng.integers(0, len(nb), MC)] for nb in null_blocks])
                        null = draws.mean(0)
                        comb_rows.append(dict(
                            scoring=scoring, exclusion=excl, group=group, term=t, k=k,
                            pairs=len(gpairs), blocks=len(by_block), stat=observed,
                            null_mean=float(null.mean()), null_p95=float(np.quantile(null, 0.95)),
                            p=(1 + (null >= observed).sum()) / (1 + MC),
                            pairs_positive=int(sum(stat_obs[x][ki, ti] > 0 for x in
                                                   [p["pair"] for p in gpairs]))))
            # guards: concentration and size vs the pair statistic
            if excl == "primary":
                emb = R._cached_osdr_embeddings()
                raw, keymap = emb
                for group, tsets in T.GROUP_SETS.items():
                    gpairs = [p for p in pairs if group in p["groups"]]
                    dn = [np.linalg.norm(raw[[keymap[s] for s in p["flight"]]], axis=1).mean()
                          - np.linalg.norm(raw[[keymap[s] for s in p["ground"]]], axis=1).mean()
                          for p in gpairs]
                    ds = [len(p["flight"]) - len(p["ground"]) for p in gpairs]
                    for t in tsets:
                        ti = TERM_NAMES.index(t)
                        for ki, k in enumerate(KS):
                            st = [stat_obs[p["pair"]][ki, ti] for p in gpairs]
                            df = pd.DataFrame(dict(st=st, dn=dn, ds=ds))
                            guard_rows.append(dict(
                                scoring=scoring, group=group, term=t, k=k, pairs=len(gpairs),
                                spearman_norm_diff=df.st.corr(df.dn, method="spearman"),
                                spearman_size_diff=df.st.corr(df.ds, method="spearman")))
        del H
    P = pd.DataFrame(pair_rows)
    CB = pd.DataFrame(comb_rows)
    prim = ((CB.scoring == S.WHITENED) & (CB.exclusion == "primary")
            & CB.group.isin(list(T.GROUP_SETS)))
    CB["holm_p"] = np.nan
    CB.loc[prim, "holm_p"] = holm(CB.loc[prim, "p"].tolist())
    CB["primary"] = prim
    P.to_csv(C.OUT / "test3_pairs.csv", index=False, float_format="%.4f")
    CB.to_csv(C.OUT / "test3_combined.csv", index=False, float_format="%.4f")
    pd.DataFrame(guard_rows).to_csv(C.OUT / "test3_guards.csv", index=False, float_format="%.4f")
    pd.DataFrame(overlap_rows).to_csv(C.OUT / "test3_overlap.csv", index=False, float_format="%.4f")

    passed = bool(((CB.holm_p < 0.05) & (CB.stat > 0) & prim).any())
    spec = specificity(pairs, index, obs_shares, ann, scoring=S.WHITENED)
    spec.to_csv(C.OUT / "test3_specificity.csv", index=False, float_format="%.4f")
    cov = coverage(ann)
    summary = dict(pairs=len(pairs), blocks=len(blocks), queries=int(len(Q)),
                   permutations_per_block=B, monte_carlo=MC,
                   osdr_identical_archs4_rows=int(len(ann["osdr_identical_rows"])),
                   osdr_identical_series_1e6=int(ann["osdr_series_1e6"].sum()),
                   osdr_accession_archs4_rows=int(len(ann["osdr_accession_rows"])),
                   osdr_excluded_series=int(ann["osdr_series"].sum()),
                   arms_short_of_1000=SHORT_ARMS,
                   spaceflight_series=int(ann["sf_series"].sum()),
                   term_coverage=cov, step1_passes=passed)
    (C.OUT / "test3_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(CB[prim].to_string())
    print(json.dumps(summary, indent=2, default=str))
    return 0


def coverage(ann: dict) -> dict:
    """Mouse ARCHS4 series in the muscle and bone tissue buckets matching each term set."""
    lab = C.corpus_labels()
    out = {}
    for bucket in ("Skeletal muscle", "Bone / cartilage", "Bone marrow"):
        rows = np.flatnonzero((lab.tissue.to_numpy() == bucket) & (lab.species.to_numpy() == "mouse"))
        if not len(rows):
            out[bucket] = "no such bucket"
            continue
        sc = ann["series_code"][rows]
        out[bucket] = {"series": int(len(np.unique(sc)))}
        for j, t in enumerate(TERM_NAMES):
            out[bucket][t] = int(len(np.unique(sc[ann["match"][rows, j]])))
    return out


def specificity(pairs, index, obs_shares, ann, scoring) -> pd.DataFrame:
    """Each term set's combined statistic against random words of similar coverage."""
    meta = C.archs4_meta()
    H = np.load(C.CACHE / f"test3_hits_{scoring}.npy")
    rng = np.random.default_rng(SEED + 2)
    rows = []
    obs_idx = index.index[index.draw == "obs"].to_numpy()
    word_cache: dict[int, frozenset] = {}

    def words_of(r: int) -> frozenset:
        w = word_cache.get(r)
        if w is None:
            w = frozenset(digest.words(T.text_of(meta.title[r], meta.source_name[r],
                                                  meta.characteristics[r])))
            word_cache[r] = w
        return w

    for group, tsets in T.GROUP_SETS.items():
        gp = {p["pair"]: p for p in pairs if group in p["groups"]}
        for ki, k in enumerate(KS):
            # kept hit rows per observed arm
            arm_rows = {}
            for q in obs_idx:
                if index.pair[q] not in gp:
                    continue
                hr = H[q]
                sc = ann["series_code"][hr]
                kept = hr[~(ann["osdr_series"][sc] | ann["sf_series"][sc])][:k]
                arm_rows[(index.pair[q], index.arm[q])] = kept
            # series -> words over the group's observed hits
            series_words = defaultdict(set)
            for kept in arm_rows.values():
                for r in kept:
                    series_words[int(ann["series_code"][r])] |= words_of(int(r))
            universe = len(series_words)
            cov = defaultdict(int)
            for ws in series_words.values():
                for w in ws:
                    cov[w] += 1

            def arm_share_word(kept, w):
                sc = ann["series_code"][kept]
                u = np.unique(sc)
                hitser = {int(ann["series_code"][r]) for r in kept if w in words_of(int(r))}
                return len(hitser) / len(u)

            def combined_word(w):
                blocks = defaultdict(list)
                for name, p in gp.items():
                    d = (arm_share_word(arm_rows[(name, "flight")], w)
                         - arm_share_word(arm_rows[(name, "ground")], w))
                    blocks[p["block"]].append(d)
                return float(np.mean([np.mean(v) for v in blocks.values()]))

            for t in tsets:
                ti = TERM_NAMES.index(t)
                tser = {int(ann["series_code"][r]) for kept in arm_rows.values() for r in kept
                        if ann["match"][r, ti]}
                c = len(tser) / universe
                rx = T.TERM_SETS[t]
                cands = [w for w, n in cov.items()
                         if 0.75 * c <= n / universe <= 1.25 * c and not rx.search(w)]
                pick = rng.choice(len(cands), min(N_RANDOM_WORDS, len(cands)), replace=False) \
                    if cands else []
                vals = np.array([combined_word(cands[i]) for i in pick])
                sh = obs_shares[(scoring, "primary")]
                term_stat = _term_combined(gp, index, sh, ki, ti)
                rows.append(dict(group=group, term=t, k=k, scoring=scoring,
                                 term_series_coverage=c, random_words=len(vals),
                                 term_stat=term_stat,
                                 random_mean=float(vals.mean()) if len(vals) else np.nan,
                                 percentile=float(((vals < term_stat).sum()
                                                   + 0.5 * (vals == term_stat).sum()) / len(vals))
                                 if len(vals) else np.nan))
    return pd.DataFrame(rows)


def _term_combined(gp, index, sh, ki, ti) -> float:
    blocks = defaultdict(list)
    for name, p in gp.items():
        f = sh[((index.pair == name) & (index.draw == "obs") & (index.arm == "flight")).to_numpy()][0]
        g = sh[((index.pair == name) & (index.draw == "obs") & (index.arm == "ground")).to_numpy()][0]
        blocks[p["block"]].append(f[ki, ti] - g[ki, ti])
    return float(np.mean([np.mean(v) for v in blocks.values()]))


if __name__ == "__main__":
    raise SystemExit(main())
