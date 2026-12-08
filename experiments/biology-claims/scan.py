"""The app's ARCHS4 scan with one addition: an own-series mask.

``masked_topk`` is a line-for-line copy of the loop in
``bridge_rna.retrieval._topk_cosine_matrix`` (same normalisation, same
whitening arithmetic, same tie-exact selection and lexsort), plus a mask
that gives -inf to every reference row in the query's own GEO series.
``identity_check`` proves that, with the mask off, it returns exactly what
the app's function returns, indices and scores, under both scorings.
Every experiment calls ``identity_check`` before using a result.
"""
from __future__ import annotations

import time

import numpy as np

import common as C  # noqa: F401  (puts the repository root on sys.path)
from bridge_rna import retrieval as R
from bridge_rna import scoring as S


def load_index():
    vecs, meta, d = R._load_archs4_index()
    return vecs


def masked_topk(vecs, Q, k: int, q_series: np.ndarray | None, series: np.ndarray | None,
                scoring: str, block_bytes: int = 400_000_000, progress: bool = False):
    Q = np.asarray(Q, dtype=np.float32)
    Q = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
    n, d = int(vecs.shape[0]), int(vecs.shape[1])
    m = Q.shape[0]
    whitening = None
    if scoring == S.WHITENED:
        whitening = S.load_whitening()
        assert whitening is not None, "cache/whitening.npz is missing"
        Qt = S.query_operator(Q, whitening)
    else:
        Qt = np.ascontiguousarray(Q.T)
    chunk = int(max(2000, min(25000, int(block_bytes) // (4 * m))))
    masked = None
    if q_series is not None:
        masked = np.flatnonzero(q_series >= 0)
    best_idx = np.zeros((m, 0), dtype=np.int64)
    best_score = np.zeros((m, 0), dtype=np.float32)
    t0 = time.time()
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        x = np.asarray(vecs[start:end], dtype=np.float32)
        x /= (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
        if whitening is None:
            block = (x @ Qt).T[:m]
        else:
            x -= whitening.mu
            block = (x @ Qt).T[:m] / whitening.row_norms[start:end]
        if masked is not None and masked.size:
            same = q_series[masked, None] == series[None, start:end]
            sub = block[masked]
            sub[same] = -np.inf
            block[masked] = sub
        take = min(k, block.shape[1])
        part = R._tie_exact_top(block, take)
        cand_idx = np.concatenate([best_idx, part + start], axis=1)
        cand_score = np.concatenate([best_score, np.take_along_axis(block, part, axis=1)], axis=1)
        keep = min(k, cand_idx.shape[1])
        sel = np.lexsort((cand_idx, -cand_score), axis=-1)[:, :keep]
        best_idx = np.take_along_axis(cand_idx, sel, axis=1)
        best_score = np.take_along_axis(cand_score, sel, axis=1)
        if progress and (start // chunk) % 20 == 0:
            print(f"    scan {end:,}/{n:,} rows, {time.time() - t0:.0f} s", flush=True)
    order = np.lexsort((best_idx, -best_score), axis=-1)
    return (np.take_along_axis(best_idx, order, axis=1),
            np.take_along_axis(best_score, order, axis=1))


def batched(vecs, Q, k, q_series, series, scoring, batch: int = 4000, **kw):
    """``masked_topk`` over query batches, so memory stays bounded."""
    out_i, out_s = [], []
    for b in range(0, len(Q), batch):
        C.check_disk()
        print(f"  {scoring}: queries {b:,}-{min(b + batch, len(Q)):,} of {len(Q):,}", flush=True)
        qs = None if q_series is None else q_series[b:b + batch]
        i, s = masked_topk(vecs, Q[b:b + batch], k, qs, series, scoring, **kw)
        out_i.append(i)
        out_s.append(s)
    return np.concatenate(out_i), np.concatenate(out_s)


def plain_cosine(vecs, Q, idx: np.ndarray) -> np.ndarray:
    """Plain cosine between each query and its candidate rows (idx -1 gives nan)."""
    Q = np.asarray(Q, dtype=np.float64)
    Q /= np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
    flat = idx.ravel()
    ok = flat >= 0
    uniq, inv = np.unique(flat[ok], return_inverse=True)
    rows = np.empty((len(uniq), Q.shape[1]), dtype=np.float64)
    for s in range(0, len(uniq), 50_000):
        rows[s:s + 50_000] = np.asarray(vecs[uniq[s:s + 50_000]], dtype=np.float64)
    rows /= np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-12)
    out = np.full(flat.shape, np.nan)
    qi = np.repeat(np.arange(len(Q)), idx.shape[1])[ok]
    out[ok] = np.einsum("ij,ij->i", Q[qi], rows[inv])
    return out.reshape(idx.shape)


def identity_check(vecs, seed: int = 7, m: int = 48, k: int = 40) -> dict:
    """With the mask off, masked_topk must equal the app's scan exactly."""
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(int(vecs.shape[0]), m, replace=False))
    Q = np.asarray(vecs[rows], dtype=np.float32)
    report = {}
    for scoring in (S.WHITENED, S.COSINE):
        ai, as_ = R._topk_cosine_matrix(vecs, Q, k, scoring=scoring)
        bi, bs = masked_topk(vecs, Q, k, None, None, scoring, block_bytes=200_000_000)
        same_i = bool(np.array_equal(ai, bi))
        same_s = bool(np.array_equal(as_, bs))
        # The production block size changes only how rows are grouped; the
        # ranking must not move and the scores may differ by float rounding only.
        ci, cs = masked_topk(vecs, Q, k, None, None, scoring, block_bytes=400_000_000)
        report[scoring] = dict(indices_identical=same_i, scores_identical=same_s,
                               production_block_indices_identical=bool(np.array_equal(ai, ci)),
                               production_block_max_score_diff=float(np.abs(as_ - cs).max()))
        if not (same_i and same_s and report[scoring]["production_block_indices_identical"]):
            raise SystemExit(f"identity check failed under {scoring}: {report}")
    return report


if __name__ == "__main__":
    v = load_index()
    print(identity_check(v))
