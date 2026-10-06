"""Staging analysis services independent of page composition.

Individual samples remain individual: no study means, biological-replicate
pooling, pathway inference, or treatment matching is performed here.
"""
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

from . import retrieval
from .comparison_records import make_record, validate
from .config import ROOT, OSDR_METADATA_PATH
from .osdr import load_osdr_samples


@lru_cache(maxsize=1)
def catalog():
    return load_osdr_samples(OSDR_METADATA_PATH)


def _hash(paths):
    h = hashlib.sha256()
    for name, path in sorted(paths.items()):
        h.update(name.encode() + b'\0')
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8*1024*1024), b''):
                h.update(block)
    return h.hexdigest()


@lru_cache(maxsize=1)
def versions():
    from manifold import paths
    data = {name: getattr(paths, name) for name in ('ARCHS4_MMAP', 'ARCHS4_LOCATIONS',
            'ARCHS4_MANIFEST', 'OSDR_EMBEDDINGS_NPY', 'OSDR_METADATA_PARQUET',
            'ARCHS4_METADATA_PARQUET', 'POINTS_META_PARQUET')}
    data['query_catalog'] = OSDR_METADATA_PATH
    implementation = list((ROOT/'bridge_rna').glob('*.py')) + list((ROOT/'manifold').rglob('*.py')) + [ROOT/'app.py']
    return {'data': _hash(data),
            'model': _hash({name: getattr(paths, name) for name in ('CHECKPOINT',
                            'CANONICAL_GENES_CSV', 'ORTHOLOGS_TXT', 'MOUSE_EXON_LENGTHS_CSV')}),
            'app': _hash({str(p.relative_to(ROOT)): p for p in implementation}),
            'pathway': 'unavailable: scorer provenance not validated'}


def _record(query_ids, filters, mode, frame):
    return make_record(query_ids=query_ids, filters=filters, mode=mode, versions=versions(),
                       results=json.loads(frame.to_json(orient='records', double_precision=15)),
                       selected_ids=[], comparisons=[])


def search(query_ids, species='all', tissue='', topk=5):
    if not query_ids or len(query_ids) > 8 or len(set(query_ids)) != len(query_ids):
        raise ValueError('Select one to eight distinct OSDR samples')
    available = set(catalog().sample_id)
    if any(sid not in available or retrieval.cached_query_vector(sid) is None for sid in query_ids):
        raise ValueError('Each selected sample needs a compatible cached embedding')
    if species not in ('all', 'human', 'mouse') or topk not in (5, 10, 30):
        raise ValueError('Unsupported search settings')
    index, locations, _ = retrieval._load_archs4_index()
    mask = np.ones(len(index), dtype=bool)
    if species != 'all':
        mask &= locations.species_id.to_numpy() == (0 if species == 'human' else 1)
    if tissue:
        annotations = retrieval._archs4_annotations()
        if annotations is None:
            raise ValueError('Derived tissue annotations are unavailable')
        if not np.array_equal(annotations.geo_accession.to_numpy(), locations.geo_accession.to_numpy()):
            raise ValueError('Metadata identities do not align with the embedding rows')
        mask &= annotations.tissue.fillna('').to_numpy() == tissue
    query = retrieval.cached_query_vector(query_ids[0])
    rows, scores = retrieval._topk_cosine_matrix(index, query, topk, candidate_mask=mask)
    frame = retrieval._annotate_from_cache(rows[0], scores[0])
    frame['archs4_index'] = rows[0]
    frame['retrieval_rank'] = np.arange(1, len(frame)+1)
    return _record(query_ids, {'species': species, 'tissue': tissue, 'topk': topk,
                              'search_species': species, 'search_tissue': tissue}, 'subset', frame), int(mask.sum())


def filter_results(origin, species, tissue):
    import pandas as pd
    if not origin:
        raise ValueError('Run a search first. A reopened snapshot cannot silently become a new search.')
    validate(origin)
    frame = pd.DataFrame(origin['results'])
    if not frame.empty:
        if species != 'all':
            frame = frame[frame.species == ('Homo sapiens' if species == 'human' else 'Mus musculus')]
        if tissue:
            frame = frame[frame.tissue == tissue]
    return _record(origin['query_ids'], {**origin['filters'], 'species': species, 'tissue': tissue},
                   'results', frame)


def select_matches(record, selected_ids):
    if not record:
        raise ValueError('Run or reopen an analysis first')
    validate(record)
    if record['versions'] != versions():
        raise ValueError('Version mismatch: saved scores remain available; run a new analysis to change selection')
    selected_ids = selected_ids or []
    by_id = {r['gsm']: r for r in record['results']}
    if len(set(selected_ids)) != len(selected_ids) or not set(selected_ids) <= set(by_id):
        raise ValueError('Selected sample identities do not match the retrieved results')
    index, locations, _ = retrieval._load_archs4_index()
    rows = [by_id[gsm]['archs4_index'] for gsm in selected_ids]
    if any(row >= len(index) for row in rows):
        raise ValueError('Saved embedding row is outside the reference index')
    if rows and locations.iloc[rows].geo_accession.tolist() != selected_ids:
        raise ValueError('Saved sample identities no longer match embedding rows')
    samples = catalog().set_index('sample_id')
    comparisons = []
    for sid in record['query_ids']:
        q = retrieval.cached_query_vector(sid)
        if q is None:
            raise ValueError('Saved query embedding is unavailable')
        q = q.astype(np.float32); q /= max(float(np.linalg.norm(q)), 1e-12)
        x = np.array(index[rows], dtype=np.float32)
        if not len(x):
            continue
        x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
        scores = x @ q
        for gsm, score in zip(selected_ids, scores):
            source = samples.loc[sid]
            comparisons.append({'sample_id': sid, 'study_id': source.study_id,
                                'tissue': str(source.tissue), 'condition': str(source.condition),
                                'strain': str(source.strain), 'sex': str(source.sex),
                                'duration': str(source.duration),
                                'gsm': gsm, 'score': float(score),
                                'score_method': 'float32 normalized dot product; individual samples',
                                'metadata_source': 'OSDR selected_sample_metadata.tsv'})
    return make_record(query_ids=record['query_ids'], filters=record['filters'], mode=record['mode'],
                       versions=record['versions'], results=record['results'],
                       selected_ids=selected_ids, comparisons=comparisons)
