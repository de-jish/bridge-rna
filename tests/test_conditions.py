"""Disease labels: the rules match the audited experiment, and the description
counts what it says it counts.

The rules in `bridge_rna/conditions.py` are a verbatim copy of
`experiments/biology-claims/labels.py` (version 2, audited by hand). The
parity test runs both on every sample of the round-2 audit, so an edit to one
copy without the other fails here. Design: docs/onboarding-clarity.md.
"""
from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest

from bridge_rna import conditions as C

ROOT = Path(__file__).resolve().parent.parent
EXPERIMENT = ROOT / "experiments" / "biology-claims"
AUDIT = EXPERIMENT / "outputs" / "label_audit_sample_v2.csv"


def _experiment_labels():
    spec = importlib.util.spec_from_file_location("bc_labels", EXPERIMENT / "labels.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["bc_labels"] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.skipif(not AUDIT.exists(), reason="audit sample not in this checkout")
def test_the_rules_give_the_audited_experiments_answer_on_every_audit_sample():
    ref = _experiment_labels()
    assert ref.VERSION == C.VERSION == 2
    with AUDIT.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) >= 200
    for r in rows:
        fields = (r["title"], r["source_name"], r["characteristics"])
        assert C.label_fields(*fields) == ref.label_fields(*fields), r["gsm"]
        # And the audit recorded the rule that fired when it was drawn.
        assert C.label_fields(*fields)[2] == r["rule"], r["gsm"]


@pytest.mark.parametrize("fields, expected", [
    (("liver tumor", "HCC", "disease state: hcc"), ("tumor", "disease", "disease:tumor")),
    (("HeLa control", "HeLa cells", "cell line: HeLa"), ("culture", None, "culture")),
    (("muscle", "gastrocnemius", "tissue: muscle"), (None, None, "none")),
])
def test_a_few_plain_cases(fields, expected):
    assert C.label_fields(*fields) == expected


def test_codes_round_trip_and_zero_means_no_label():
    assert C.code_for(None, None) == 0 and C.name_for(0) == ""
    assert C.name_for(C.code_for("culture", None)) == "Cultured cells"
    assert C.name_for(C.code_for("any", "control")) == C.CONTROL_NAME
    assert C.name_for(C.code_for("tumor", "control")) == C.CONTROL_NAME
    for fam in C.FAMILIES:
        assert C.name_for(C.code_for(fam, "disease")) == C.FAMILY_NAMES[fam]
    # int8 storage.
    assert len(C.LABEL_CODES) < 128


def _table():
    tumor = C.code_for("tumor", "disease")
    control = C.code_for("any", "control")
    culture = C.code_for("culture", None)
    rows = pd.DataFrame({"code": [tumor, tumor, 0, control, culture, 0]})
    rates = pd.DataFrame([
        ("Liver", "Mus musculus", tumor, 0.10),
        ("Liver", "Mus musculus", control, 0.20),
        ("Liver", "Mus musculus", culture, 0.05),
        ("Skeletal muscle", "Mus musculus", tumor, 0.01),
    ], columns=["tissue", "species", "code", "rate"])
    return C.table_from_frames(rows, rates)


def test_describe_counts_by_label_and_conditions_the_expectation_on_tissue():
    hits = [
        {"archs4_index": 0, "gse": "GSE1", "tissue": "Liver", "species": "Mus musculus"},
        {"archs4_index": 1, "gse": "GSE2", "tissue": "Liver", "species": "Mus musculus"},
        {"archs4_index": 2, "gse": "GSE2", "tissue": "Skeletal muscle", "species": "Mus musculus"},
        {"archs4_index": 3, "gse": "GSE3", "tissue": "Liver", "species": "Mus musculus"},
        {"archs4_index": 4, "gse": "GSE4", "tissue": "Liver", "species": "Mus musculus"},
    ]
    d = C.describe(hits, _table())
    assert d["status"] == "ok" and d["total"] == 5
    by_name = {lab["name"]: lab for lab in d["labels"]}
    cancer = by_name["Cancer"]
    assert cancer["count"] == 2 and cancer["series"] == 2
    # Four liver matches at 0.10 and one muscle match at 0.01.
    assert cancer["expected"] == pytest.approx(0.41)
    assert cancer["ratio"] == pytest.approx(2 / 0.41)
    assert by_name[C.CONTROL_NAME]["kind"] == "control"
    # Cultures are not shown as a label; they count as unlabelled.
    assert "Cultured cells" not in by_name
    assert d["unlabelled"] == 2
    # Diseases are listed before controls.
    assert [lab["kind"] for lab in d["labels"]] == ["disease", "control"]


def test_describe_says_when_it_cannot_answer():
    assert C.describe([{"archs4_index": 0}], None)["status"] == "unavailable"
    assert C.describe([], _table())["status"] == "empty"
    assert "precompute/build_conditions.py" in C.message({"status": "unavailable"})
    assert C.message({"status": "empty"}) == ""
    # A hit with no index row, or one the table does not hold, is unknown,
    # never "unlabelled": the supplied-table and subprocess paths carry none.
    d = C.describe([{"archs4_index": 10**7, "tissue": "Liver", "species": "Mus musculus"},
                    {"gsm": "GSM1"}, {"archs4_index": None}, {"archs4_index": "1e309"}],
                   _table())
    assert d["status"] == "unplaced" and d["unplaced"] == 4 and d["labels"] == []
    assert "cannot be looked up" in C.message(d)
    assert "None of these" not in C.message(d)
    # Mixed: only the placed hits are counted, and the rest are reported.
    d = C.describe([{"archs4_index": 0, "gse": "GSE1", "tissue": "Liver", "species": "Mus musculus"},
                    {"gsm": "GSM2"}], _table())
    assert d["status"] == "ok" and d["total"] == 1 and d["unplaced"] == 1
    # A placed hit with no label is unlabelled.
    d = C.describe([{"archs4_index": 2, "tissue": "Liver", "species": "Mus musculus"}], _table())
    assert d["labels"] == [] and d["unlabelled"] == 1
    assert "None of these matches" in C.message(d)


def test_describe_all_covers_both_arms_of_a_comparison():
    hit = {"archs4_index": 0, "gse": "GSE1", "tissue": "Liver", "species": "Mus musculus"}
    payload = {"hits": [hit], "comparison": {"hits_b": [hit, hit]}}
    out = C.describe_all(payload, _table(), load=False)
    assert [d["total"] for d in out] == [1, 2]
    assert len(C.describe_all({"hits": [hit]}, _table(), load=False)) == 1


def test_the_hover_says_it_describes_wording_not_a_diagnosis():
    label = {"name": "Cancer", "count": 9, "series": 2, "expected": 2.83}
    text = C.label_title(label, 100)
    assert "9 of these 100" in text and "2 studies" in text and "2.8" in text
    assert "not a diagnosis" in text


def test_the_results_view_draws_the_labels_under_shared_terms():
    from dash import html

    from bridge_rna import digest
    from bridge_rna import results_view as RV

    hits = [{"gsm": f"GSM{i}", "gse": f"GSE{i}", "title": "liver tumor",
             "archs4_index": i, "tissue": "Liver", "species": "Mus musculus"}
            for i in range(2)]
    stored = RV.describe_payload({"hits": hits}, digest.TermTable({"liver": 2}, 1000),
                                 conditions_table=_table())
    children, style = RV.render_digest(stored)
    text = str(html.Div(children).to_plotly_json())
    assert style == {}
    assert "Disease labels" in text and "Cancer" in text and "2/2" in text
    assert "'disease-labels'" in text or '"disease-labels"' in text
    assert "expected 0.2" in text


@pytest.mark.skipif(not C.available(), reason="conditions artifact not built here")
def test_the_built_artifact_covers_every_index_row_with_a_known_code():
    from manifold import paths

    rows = pd.read_parquet(paths.ARCHS4_CONDITIONS_PARQUET)
    assert len(rows) == 940_455
    assert rows["code"].between(0, len(C.LABEL_CODES) - 1).all()
    rates = pd.read_parquet(paths.ARCHS4_CONDITION_RATES_PARQUET)
    total = rates.groupby(["tissue", "species"])["rate"].sum()
    assert (total <= 1 + 1e-9).all()


def _builder():
    spec = importlib.util.spec_from_file_location(
        "build_conditions", ROOT / "precompute" / "build_conditions.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _points(tmp_path, dataset, src_index, species_id):
    path = tmp_path / "points_meta.parquet"
    pd.DataFrame({"dataset": dataset, "src_index": src_index,
                  "species_id": species_id}).to_parquet(path)
    return path


def test_the_builder_joins_species_only_onto_a_matching_point_table(tmp_path, monkeypatch):
    build = _builder()
    good = _points(tmp_path, [0, 0, 0, 1], [0, 1, 2, 0], [0, 1, 0, 1])
    monkeypatch.setattr(build.paths, "POINTS_META_PARQUET", good)
    assert list(build.species_of(3)) == ["Homo sapiens", "Mus musculus", "Homo sapiens"]
    # A partial metadata build (fetch_archs4_meta.py --limit) is refused.
    with pytest.raises(SystemExit, match="--limit"):
        build.species_of(2)
    # Rows out of order are refused rather than paired with the wrong species.
    bad = _points(tmp_path, [0, 0, 0, 1], [1, 0, 2, 0], [0, 1, 0, 1])
    monkeypatch.setattr(build.paths, "POINTS_META_PARQUET", bad)
    with pytest.raises(SystemExit, match="in order"):
        build.species_of(3)
