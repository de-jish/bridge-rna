import numpy as np
import pytest

from bridge_rna.retrieval import _topk_cosine_matrix


def test_subset_is_ranked_before_top_k_and_differs_from_filtering_results():
    vectors = np.array([[1, 0], [.99, .1], [.8, .6], [.6, .8]], dtype=np.float16)
    query = np.array([1, 0], dtype=np.float32)
    eligible = np.array([False, False, True, True])
    global_rows, _ = _topk_cosine_matrix(vectors, query, 2)
    rows, scores = _topk_cosine_matrix(vectors, query, 2, candidate_mask=eligible)
    assert global_rows[0][eligible[global_rows[0]]].tolist() == []
    assert rows.tolist() == [[2, 3]]
    np.testing.assert_allclose(scores, [[.8, .6]], atol=3e-4)


def test_subset_matches_independent_dense_reference_across_blocks():
    rng = np.random.default_rng(1901)
    vectors = rng.normal(size=(5201, 17)).astype(np.float16)
    queries = rng.normal(size=(3, 17)).astype(np.float32)
    eligible = rng.random(len(vectors)) < .04
    # Independent, complete score matrix provides the trusted reference.
    x = vectors.astype(np.float64)
    q = queries.astype(np.float64)
    dense = (x / np.linalg.norm(x, axis=1)[:, None]) @ (q / np.linalg.norm(q, axis=1)[:, None]).T
    dense[~eligible] = -np.inf
    expected = np.argsort(-dense, axis=0)[:7].T
    actual, scores = _topk_cosine_matrix(vectors, queries, 7, block_bytes=1, candidate_mask=eligible)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_allclose(scores, np.take_along_axis(dense.T, expected, axis=1), atol=3e-7)


def test_empty_subset_returns_no_samples_and_all_rows_preserve_exact_results():
    x = np.random.default_rng(2).normal(size=(20, 7)).astype(np.float16)
    q = x[0].astype(np.float32)
    base = _topk_cosine_matrix(x, q, 5)
    all_rows = _topk_cosine_matrix(x, q, 5, candidate_mask=np.ones(20, dtype=bool))
    for a, b in zip(base, all_rows):
        np.testing.assert_array_equal(a, b)
    empty = _topk_cosine_matrix(x, q, 5, candidate_mask=np.zeros(20, dtype=bool))
    assert empty[0].shape == empty[1].shape == (1, 0)


@pytest.mark.parametrize('mask', [np.ones(19, dtype=bool), np.ones(20, dtype=int), np.ones((20, 1), dtype=bool)])
def test_invalid_candidate_masks_are_rejected(mask):
    with pytest.raises(ValueError, match='mask'):
        _topk_cosine_matrix(np.ones((20, 3)), np.ones(3), 3, candidate_mask=mask)
