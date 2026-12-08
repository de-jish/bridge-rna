"""Test 3, step 2 (pre-registered) and a step-1 robustness check (post hoc).

Step 2 runs because step 1 passed.  For each tissue group, every GEO word is
scored by how much more often it appears in *flight-only* hit series (series in
the flight arm's top 1,000 and not the ground arm's) than in *ground-only* hit
series, combined over pairs as in step 1 (mean over blocks of the mean over the
block's pairs), with a permutation p-value from the same re-pooled,
re-retrieved arms.  Whitened scoring, primary exclusions, k = 1,000.
A series' words are the digest words of its hit samples' title, source name
and characteristics.  Every word reported is a hypothesis, not a finding.

The leave-one-block-out check (added after step 1 was read) recomputes the one
step-1 test that passed with each block left out in turn.

    python test3_step2.py   # writes outputs/test3_step2_words.csv, outputs/test3_lobo.csv
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

import common as C
import terms as T
import test3_spaceflight as T3
from bridge_rna import digest
from bridge_rna import scoring as S

K = 1000
MC = 20_000
MIN_SERIES = 5          # a word must sit in at least this many observed only-series
TOP = 25


def setup():
    pairs = T3.pairs_from_cohorts()
    blocks = T3.build_blocks(pairs)
    Q, index = T3.build_queries(pairs, blocks)
    assert np.array_equal(np.load(C.CACHE / "test3_queries.npy"), Q), "queries changed"
    H = np.load(C.CACHE / f"test3_hits_{S.WHITENED}.npy")
    z = np.load(C.CACHE / "test3_corpus.npz")
    ann = {k: z[k] for k in z.files}
    return pairs, blocks, index, H, ann


def lobo(pairs, index, H, ann, rng) -> pd.DataFrame:
    """Leave-one-block-out for muscle / disuse / k = 1,000 (whitened, primary)."""
    ti = T3.TERM_NAMES.index("disuse")
    ki = T3.KS.index(K)
    gp = [p for p in pairs if "muscle" in p["groups"]]
    stat_obs, stat_null = {}, {}
    for p in gp:
        sel = (index.pair == p["pair"]).to_numpy()
        sub = index[sel]
        rows = np.flatnonzero(sel)

        def share(q):
            return T3.arm_shares(H[q], ann, "primary")[0][ki, ti]

        f = share(rows[((sub.draw == "obs") & (sub.arm == "flight")).to_numpy()][0])
        g = share(rows[((sub.draw == "obs") & (sub.arm == "ground")).to_numpy()][0])
        stat_obs[p["pair"]] = f - g
        nd = int((sub.draw != "obs").sum() // 2)
        stat_null[p["pair"]] = np.array([
            share(rows[((sub.draw == d) & (sub.arm == "flight")).to_numpy()][0])
            - share(rows[((sub.draw == d) & (sub.arm == "ground")).to_numpy()][0])
            for d in range(nd)])
    by_block = defaultdict(list)
    for p in gp:
        by_block[p["block"]].append(p["pair"])
    out = []
    for left in [None] + list(by_block):
        keep = {b: v for b, v in by_block.items() if b != left}
        obs = np.mean([np.mean([stat_obs[x] for x in v]) for v in keep.values()])
        nulls = [np.mean([stat_null[x] for x in v], axis=0) for v in keep.values()]
        null = np.stack([nb[rng.integers(0, len(nb), MC)] for nb in nulls]).mean(0)
        out.append(dict(left_out="none" if left is None else ";".join(by_block[left]),
                        blocks=len(keep), stat=obs, null_mean=null.mean(),
                        p=(1 + (null >= obs).sum()) / (1 + MC)))
    return pd.DataFrame(out)


def words_step2(pairs, index, H, ann, meta, rng) -> pd.DataFrame:
    sc_all = ann["series_code"]
    # vocabulary over every hit row the group's queries touch
    row_words: dict[int, frozenset] = {}

    def words_of(r: int) -> frozenset:
        w = row_words.get(r)
        if w is None:
            w = frozenset(digest.words(T.text_of(meta.title[r], meta.source_name[r],
                                                  meta.characteristics[r])))
            row_words[r] = w
        return w

    def arm(q: int) -> dict:
        ser = defaultdict(set)
        for r in T3._kept(H[q], ann, "primary")[:K]:
            ser[int(sc_all[r])] |= words_of(int(r))
        return ser

    obs_q = index.index[index.draw == "obs"].to_numpy()
    for q in obs_q:
        arm(q)                                   # fills the word cache for the vocabulary
    vocab = sorted({w for ws in row_words.values() for w in ws})
    col = {w: i for i, w in enumerate(vocab)}
    V = len(vocab)

    class _Arms:
        def __getitem__(self, q):
            return arm(q)
    arms = _Arms()

    def only_vec(a: dict, b: dict, cmap: dict, n: int):
        only = [s for s in a if s not in b]
        v = np.zeros(n)
        for s in only:
            for w in a[s]:
                j = cmap.get(w)
                if j is not None:
                    v[j] += 1
        return v, len(only)

    rows = []
    pos = {(index.pair[q], index.draw[q], index.arm[q]): q for q in range(len(index))}
    for group in ("muscle", "bone", "all"):
        gp = [p for p in pairs if group in p["groups"]]

        def diff(p, d, cmap, n):
            a = arms[pos[(p["pair"], d, "flight")]]
            b = arms[pos[(p["pair"], d, "ground")]]
            vf, nf = only_vec(a, b, cmap, n)
            vg, ng = only_vec(b, a, cmap, n)
            return vf / max(nf, 1) - vg / max(ng, 1), vf, vg, nf, ng

        # observed, over the full vocabulary, decides which words are tested
        obs_pair, cnt_f, cnt_g, n_f, n_g = {}, np.zeros(V), np.zeros(V), 0, 0
        for p in gp:
            o, vf, vg, nf, ng = diff(p, "obs", col, V)
            obs_pair[p["pair"]] = o
            cnt_f += vf
            cnt_g += vg
            n_f += nf
            n_g += ng
        eligible = (cnt_f + cnt_g) >= MIN_SERIES
        idx = np.flatnonzero(eligible)
        ecol = {vocab[i]: j for j, i in enumerate(idx)}
        null_pair = {}
        for p in gp:
            nd = int(((index.pair == p["pair"]) & (index.draw != "obs")).sum() // 2)
            null_pair[p["pair"]] = np.stack(
                [diff(p, d, ecol, len(idx))[0] for d in range(nd)]).astype(np.float32)
        by_block = defaultdict(list)
        for p in gp:
            by_block[p["block"]].append(p["pair"])
        obs = np.mean([np.mean([obs_pair[x] for x in v], axis=0) for v in by_block.values()], axis=0)
        bnull = [np.mean([null_pair[x] for x in v], axis=0) for v in by_block.values()]
        exceed = np.zeros(eligible.sum())
        for start in range(0, MC, 1000):
            draw = sum(nb[rng.integers(0, len(nb), 1000)] for nb in bnull) / len(bnull)
            exceed += (draw >= obs[eligible]).sum(0)
        pvals = (1 + exceed) / (1 + MC)
        df = pd.DataFrame(dict(group=group, word=[vocab[i] for i in idx], stat=obs[idx],
                               flight_only_series=cnt_f[idx].astype(int),
                               ground_only_series=cnt_g[idx].astype(int), p=pvals))
        df["flight_only_series_total"] = n_f
        df["ground_only_series_total"] = n_g
        # Benjamini-Hochberg over the eligible words of this group
        order = np.argsort(df.p.to_numpy())
        q = df.p.to_numpy()[order] * len(df) / (np.arange(len(df)) + 1)
        q = np.minimum.accumulate(q[::-1])[::-1]
        df["bh_q"] = np.empty(len(df))
        df.loc[df.index[order], "bh_q"] = np.minimum(q, 1)
        df["words_tested"] = len(df)
        rows.append(df.sort_values(["p", "stat"], ascending=[True, False]).head(TOP))
        print(group, "words tested", len(df), "min p", df.p.min(), "min q", df.bh_q.min(), flush=True)
    return pd.concat(rows, ignore_index=True)


def main() -> int:
    C.check_disk()
    pairs, blocks, index, H, ann = setup()
    rng = np.random.default_rng(T3.SEED + 3)
    L = lobo(pairs, index, H, ann, rng)
    L.to_csv(C.OUT / "test3_lobo.csv", index=False, float_format="%.4f")
    print(L.to_string(), flush=True)
    W = words_step2(pairs, index, H, ann, C.archs4_meta(), rng)
    W.to_csv(C.OUT / "test3_step2_words.csv", index=False, float_format="%.4f")
    print(W.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
