import json

import pytest

from bridge_rna.comparison_records import encode, reopen, csv_export, make_record


def record():
    return make_record(query_ids=['OSD-100|sample'], filters={'species': 'mouse'},
                       mode='subset', versions={'data': 'd1', 'model': 'm1', 'app': 'a1', 'pathway': 'unavailable'},
                       results=[{'gsm': 'GSM1', 'score': .9, 'archs4_index': 0}],
                       selected_ids=['GSM1'], comparisons=[{'sample_id': 'OSD-100|sample', 'gsm': 'GSM1', 'score': .9,
                       'study_id': 'OSD-100', 'tissue': '', 'condition': '', 'score_method': 'cosine', 'metadata_source': 'fixture'}])


def test_saved_results_restore_exactly_without_recomputation():
    original = record()
    restored, status = reopen(encode(original), original['versions'])
    assert restored == original
    assert status == 'exact'


def test_changed_versions_restore_only_the_recorded_snapshot():
    original = record()
    restored, status = reopen(encode(original), {**original['versions'], 'data': 'd2'})
    assert status == 'snapshot_only'
    assert restored['results'] == original['results']


@pytest.mark.parametrize('change', [
    lambda r: r.update(schema_version=999),
    lambda r: r['results'][0].update(score=float('nan')),
    lambda r: r['results'].append(r['results'][0]),
    lambda r: r.update(selected_ids=['GSM_unknown']),
    lambda r: r.update(query_ids=['same', 'same']),
    lambda r: r.update(mode='unspecified'),
    lambda r: r['comparisons'][0].pop('tissue'),
    lambda r: r['comparisons'][0].update(condition=42),
])
def test_invalid_records_are_rejected(change):
    original = record(); change(original)
    with pytest.raises(ValueError):
        reopen(json.dumps(original), record()['versions'])


def test_csv_escapes_formula_strings_and_preserves_numeric_scores():
    text = csv_export([{'gsm': 'GSM1', 'title': '=HYPERLINK("bad")', 'score': .9}])
    assert "'=HYPERLINK" in text
    assert '0.9' in text


def test_csv_escapes_untrusted_metadata_headers():
    assert csv_export([{'=1+1': 'metadata'}]).startswith("'=1+1")


def test_version_hash_uses_logical_names_for_external_assets(tmp_path):
    from bridge_rna.comparison_service import _hash
    one = tmp_path / 'one'; one.write_bytes(b'abc')
    two = tmp_path / 'two'; two.write_bytes(b'abc')
    assert _hash({'corpus': one}) == _hash({'corpus': two})
    two.write_bytes(b'abd')
    assert _hash({'corpus': one}) != _hash({'corpus': two})
