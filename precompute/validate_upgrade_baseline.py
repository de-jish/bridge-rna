"""Offline regression and subset-search evidence on the pinned local corpus.

Run from the staging checkout with its existing data and cache. Writes evidence
only; never rebuilds scientific assets or touches production.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from bridge_rna import retrieval


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=Path('manifests/baseline.json'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text())
    index, locations, _ = retrieval._load_archs4_index()
    results = []
    for item in baseline['queries']:
        sid = item['sample_id']
        start = time.perf_counter()
        hits = retrieval.run_cached_query_retrieval(sid, 30)
        elapsed = time.perf_counter() - start
        expected = item['hits']
        assert hits.gsm.tolist() == [h['gsm'] for h in expected], sid
        np.testing.assert_array_equal(hits.score.to_numpy(dtype=np.float32),
                                      np.array([h['score'] for h in expected], dtype=np.float32))
        query = retrieval.cached_query_vector(sid).astype(np.float64)
        query /= np.linalg.norm(query)
        # Independent complete float64 score vector, never a running top-k.
        reference = np.empty(len(index), dtype=np.float64)
        for start in range(0, len(index), 4000):
            x = np.array(index[start:start+4000], dtype=np.float64)
            reference[start:start+len(x)] = (x @ query) / np.linalg.norm(x, axis=1)
        species = {}
        for label, species_id in [('human', 0), ('mouse', 1)]:
            mask = locations.species_id.to_numpy() == species_id
            start = time.perf_counter()
            rows, scores = retrieval._topk_cosine_matrix(index, query.astype(np.float32), 30,
                                                         candidate_mask=mask)
            subset_seconds = time.perf_counter() - start
            eligible = np.flatnonzero(mask)
            exact = eligible[np.argsort(-reference[eligible])[:30]]
            np.testing.assert_allclose(scores[0], reference[rows[0]], atol=3e-7, rtol=0)
            # Float32 rounding can exchange genuine near ties. Report it explicitly.
            identical_order = rows[0].tolist() == exact.tolist()
            assert set(rows[0]) == set(exact), 'Subset top-30 membership differs from float64 reference'
            frame = retrieval._annotate_from_cache(rows[0], scores[0])
            frame['archs4_index'] = rows[0]
            species[label] = {'corpus_count': int(mask.sum()), 'seconds': subset_seconds,
                              'float64_reference_same_order': identical_order,
                              'max_score_error': float(np.max(np.abs(scores[0]-reference[rows[0]]))),
                              'hits': json.loads(frame.to_json(orient='records', double_precision=15))}
        results.append({'sample_id': sid, 'unfiltered_exact_match': True,
                        'unfiltered_seconds': elapsed, 'subsets': species,
                        'unfiltered_hits': json.loads(hits.to_json(orient='records', double_precision=15))})
    result = {'schema_version': 1, 'scope': 'local staging; no server runtime measurement',
              'queries': results, 'peak_rss_bytes_macos': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print('Verified', len(results), 'unchanged queries and', len(results)*2, 'exact-reference subsets')


if __name__ == '__main__':
    main()
