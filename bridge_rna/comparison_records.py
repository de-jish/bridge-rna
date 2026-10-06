"""Portable, bounded comparison snapshots. Loading never initiates a search."""
from __future__ import annotations

import csv
from datetime import datetime, timezone
import io
import json
import math

MAX_BYTES = 2_000_000
ELIGIBILITY = {
    'version': 'individual-samples-v1',
    'aggregation': 'none',
    'required': ['stable sample ID', 'compatible cached embedding'],
    'missing_annotations': 'retained; never interpreted as a negative finding',
    'group_comparisons': 'unavailable until treatment, replicate and arm eligibility is validated',
}


def _unique_strings(values, maximum):
    return (isinstance(values, list) and len(values) <= maximum
            and all(isinstance(v, str) and 0 < len(v) <= 500 for v in values)
            and len(set(values)) == len(values))


def validate(record):
    if not isinstance(record, dict) or record.get('schema_version') != 1:
        raise ValueError('Unsupported comparison format or schema version')
    required = {'schema_version', 'created_utc', 'query_ids', 'filters', 'mode', 'versions',
                'results', 'selected_ids', 'comparisons', 'eligibility'}
    if set(record) != required:
        raise ValueError('Comparison fields do not match schema version 1')
    if not _unique_strings(record['query_ids'], 8) or not record['query_ids']:
        raise ValueError('Expected one to eight unique query IDs')
    if record['mode'] not in ('subset', 'results'):
        raise ValueError('Unknown filtering mode')
    versions = record['versions']
    if not isinstance(versions, dict) or set(versions) != {'data', 'model', 'app', 'pathway'}:
        raise ValueError('Missing version provenance')
    if not all(isinstance(v, str) and 0 < len(v) <= 200 for v in versions.values()):
        raise ValueError('Invalid version provenance')
    if not isinstance(record['filters'], dict) or set(record['filters']) - {'species', 'tissue', 'topk', 'search_species', 'search_tissue'}:
        raise ValueError('Unsupported filters')
    if record['filters'].get('species', 'all') not in ('all', 'mouse', 'human'):
        raise ValueError('Unsupported species filter')
    if record['filters'].get('search_species', 'all') not in ('all', 'mouse', 'human'):
        raise ValueError('Unsupported original search filter')
    if not isinstance(record['filters'].get('search_tissue', ''), str):
        raise ValueError('Invalid original tissue filter')
    if not isinstance(record['filters'].get('tissue', ''), str):
        raise ValueError('Invalid tissue filter')
    if record['filters'].get('topk', 5) not in (5, 10, 30):
        raise ValueError('Unsupported retrieval depth')
    if record['eligibility'] != ELIGIBILITY:
        raise ValueError('Unknown annotation eligibility rules')
    try:
        datetime.fromisoformat(record['created_utc'])
    except (ValueError, TypeError):
        raise ValueError('Invalid creation timestamp') from None
    rows = record['results']
    if not isinstance(rows, list) or len(rows) > 30 or not all(isinstance(r, dict) for r in rows):
        raise ValueError('Invalid result table')
    gsms = [r.get('gsm') for r in rows]
    if not _unique_strings(gsms, 30):
        raise ValueError('Duplicate or invalid sample identity')
    if not _unique_strings(record['selected_ids'], 30) or not set(record['selected_ids']) <= set(gsms):
        raise ValueError('Selected samples are absent from saved results')
    comparisons = record['comparisons']
    if not isinstance(comparisons, list) or len(comparisons) > 240:
        raise ValueError('Invalid comparison table')
    pairs = set()
    for row in rows + comparisons:
        if not isinstance(row, dict):
            raise ValueError('Invalid sample row')
        score = row.get('score')
        if type(score) not in (int, float) or not math.isfinite(score) or not -1.000001 <= score <= 1.000001:
            raise ValueError('Invalid cosine score')
        if any(not isinstance(k, str) or isinstance(v, (dict, list)) for k, v in row.items()):
            raise ValueError('Expected flat sample metadata')
    for row in comparisons:
        required_strings = ('sample_id', 'gsm', 'study_id', 'tissue', 'condition',
                            'score_method', 'metadata_source')
        if any(not isinstance(row.get(key), str) for key in required_strings):
            raise ValueError('Missing comparison annotations or provenance')
        pair = (row.get('sample_id'), row.get('gsm'))
        if pair in pairs or pair[0] not in record['query_ids'] or pair[1] not in record['selected_ids']:
            raise ValueError('Comparison sample identities do not align')
        pairs.add(pair)
    if len(pairs) != len(record['query_ids']) * len(record['selected_ids']):
        raise ValueError('Incomplete comparison score matrix')
    for row in rows:
        if type(row.get('archs4_index')) is not int or row['archs4_index'] < 0:
            raise ValueError('Missing embedding row identity')
    return record


def make_record(*, query_ids, filters, mode, versions, results, selected_ids, comparisons):
    return validate({'schema_version': 1, 'created_utc': datetime.now(timezone.utc).isoformat(),
                     'query_ids': query_ids, 'filters': filters, 'mode': mode, 'versions': versions,
                     'results': results, 'selected_ids': selected_ids, 'comparisons': comparisons,
                     'eligibility': dict(ELIGIBILITY)})


def encode(record):
    payload = json.dumps(validate(record), allow_nan=False, indent=2)
    if len(payload.encode()) > MAX_BYTES:
        raise ValueError('Saved comparison exceeds 2 MB limit')
    return payload


def reopen(payload, current_versions):
    if len(payload.encode()) > MAX_BYTES:
        raise ValueError('Saved comparison exceeds 2 MB limit')
    def reject_constant(value):
        raise ValueError('Nonfinite JSON value')
    def unique_object(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('Duplicate JSON field')
            result[key] = value
        return result
    try:
        record = validate(json.loads(payload, parse_constant=reject_constant, object_pairs_hook=unique_object))
    except (RecursionError, json.JSONDecodeError) as exc:
        raise ValueError('Invalid comparison JSON') from exc
    return record, 'exact' if record['versions'] == current_versions else 'snapshot_only'


def csv_export(rows):
    if not rows:
        return ''
    columns = list(dict.fromkeys(k for row in rows for k in row))
    stream = io.StringIO(newline='')
    def safe(value):
        return "'" + value if isinstance(value, str) and value.lstrip().startswith(('=', '+', '-', '@', '\t', '\r')) else value
    writer = csv.writer(stream)
    writer.writerow([safe(key) for key in columns])
    for row in rows:
        writer.writerow([safe(row.get(key, '')) for key in columns])
    return stream.getvalue()
