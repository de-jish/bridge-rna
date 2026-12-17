"""File ingestion: the fourth query-vector source.

The Retrieve view can embed an uploaded OSDR counts file live and retrieve its
Earth analogs. These tests pin the two properties that make that trustworthy:

1. The uploaded path reuses the *exact* cosine scan and offline annotation the
   cached path uses, so its output carries the same schema and the same
   `archs4_index` map join. This is checked without torch, against the synthetic
   corpus, by feeding a known query vector in.
2. The live embedding is byte-for-byte the vector the corpus was built with, so
   a cosine score against ARCHS4 means the same thing for an uploaded sample as
   for a catalog one. This is checked end to end when the model is available.

Invariant 1 (the gene-digest gate) is enforced before any vector is produced,
and the serving package still never imports torch at module scope.
"""

from __future__ import annotations

import ast
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from bridge_rna import retrieval
from bridge_rna.preflight import preflight_retrieval_requirements
from bridge_rna.retrieval import UPLOAD_MODE
from bridge_rna.util import RetrievalError

REPO = Path(__file__).resolve().parent.parent

_MISSING, _RESOLVED = preflight_retrieval_requirements()
_HAVE_MODEL = (
    not _MISSING
    and _RESOLVED.get("checkpoint") is not None
    and Path(str(_RESOLVED["checkpoint"])).exists()
)
_HAVE_STACK = (
    _RESOLVED.get("canonical_genes") is not None
    and Path(str(_RESOLVED["canonical_genes"])).exists()
    and importlib.util.find_spec("torch") is not None
)


# --- The retrieval half: reuses the cached scan, no torch, no model ---------

@pytest.fixture
def _point_at_fixture(monkeypatch, corpus):
    """Aim the ARCHS4 loaders at the synthetic stub (mirrors test_retrieval)."""
    retrieval._cached_osdr_embeddings.cache_clear()
    retrieval._archs4_annotations.cache_clear()
    retrieval._ARCHS4_CACHE.clear()
    monkeypatch.setattr(
        retrieval, "EMBEDDING_DIR",
        corpus["bridge_rna_root"] / "archs4_sample_embeddings_full")
    yield
    retrieval._cached_osdr_embeddings.cache_clear()
    retrieval._archs4_annotations.cache_clear()
    retrieval._ARCHS4_CACHE.clear()


def test_uploaded_path_returns_the_true_topk_with_full_annotation(
    monkeypatch, corpus, _point_at_fixture
):
    """Given a query vector, the uploaded path must match the cached path exactly.

    The two differ only in where the vector comes from, so with the embedding
    step stubbed out the uploaded path must return the true brute-force cosine
    ranking, annotated from the local cache, with the map join intact.
    """
    key = str(corpus["osdr_metadata"]["sample_key"].iloc[2])
    qvec = retrieval.cached_query_vector(key).astype(np.float32)
    monkeypatch.setattr(retrieval, "embed_uploaded_counts", lambda *a, **k: qvec)

    hits = retrieval.run_uploaded_retrieval(
        counts_path="ignored.csv", sample_column="s", topk=10,
        entrez_email="", enable_biopython_metadata=False,
    )

    q = qvec.astype(np.float64)
    q /= np.linalg.norm(q)
    vecs, _, _ = retrieval._load_archs4_index()
    x = np.asarray(vecs, dtype=np.float64)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    truth = np.argsort(-(x @ q))[:10]

    assert hits["archs4_index"].tolist() == truth.tolist()
    assert hits["score"].is_monotonic_decreasing
    for col in ("gsm", "gse", "title", "tissue", "species", "archs4_index"):
        assert col in hits.columns
    assert hits["gsm"].str.startswith("GSM").all()


def test_uploaded_search_keeps_top_250_in_the_same_scan(
    monkeypatch, corpus, _point_at_fixture
):
    key = str(corpus["osdr_metadata"]["sample_key"].iloc[2])
    qvec = retrieval.cached_query_vector(key).astype(np.float32)
    monkeypatch.setattr(retrieval, "embed_uploaded_counts", lambda *a, **k: qvec)

    calls = []
    real = retrieval._topk_cosine_from_memmap

    def counted(index_vecs, q_vec, k, scoring="cosine"):
        calls.append(k)
        return real(index_vecs, q_vec, k, scoring=scoring)

    monkeypatch.setattr(retrieval, "_topk_cosine_from_memmap", counted)
    hits, neighborhood, profile = retrieval.run_uploaded_retrieval_with_neighborhood(
        counts_path="ignored.csv", sample_column="s", topk=5,
        neighborhood_depth=250, enable_biopython_metadata=False,
    )

    assert calls == [retrieval.SCORE_PROFILE_DEPTH]
    assert profile[:5] == hits["score"].tolist()
    assert len(hits) == 5
    assert len(neighborhood) == 250
    assert hits["archs4_index"].tolist() == neighborhood.head(5)["archs4_index"].tolist()
    assert hits["score"].tolist() == neighborhood.head(5)["score"].tolist()


def test_uploaded_retrieval_errors_cleanly_on_a_missing_file(monkeypatch):
    """A missing counts file surfaces as a clean RetrievalError, not a traceback."""
    fake = {k: REPO / "nope"
            for k in ("checkpoint", "orthologs", "canonical_genes", "mouse_exon_lengths")}
    monkeypatch.setattr(retrieval, "preflight_retrieval_requirements", lambda **_: ([], fake))
    with pytest.raises(RetrievalError):
        retrieval.embed_uploaded_counts(REPO / "does_not_exist.csv", "s")


# --- Callback wiring --------------------------------------------------------

def test_the_banner_names_the_uploaded_path():
    from bridge_rna.callbacks import _retrieval_phrase

    phrase = _retrieval_phrase(UPLOAD_MODE).lower()
    assert "upload" in phrase and "live" in phrase


def test_uploaded_query_series_carries_what_the_figure_and_panel_read():
    from bridge_rna.payloads import _uploaded_query_series

    q = _uploaded_query_series("mysample.csv", "SampleA")
    assert q["sample_name"] == "SampleA"
    assert q["sample_id"].startswith("UPLOAD|")
    for field in ("study_id", "tissue", "condition", "strain", "sex", "duration"):
        assert field in q.index


def test_a_staged_upload_is_bounded_to_one_file_per_session():
    """Staging must not leave a counts matrix on disk per upload, forever.

    The first version wrote a `delete=False` temp file per upload and removed
    none of them: one looped E2E run left 32 files and 29 MB behind, and they
    outlived the process. Every staged file now lives in one process-owned
    directory, and the next upload in a session removes the previous one.
    """
    from bridge_rna import callbacks

    first = Path(callbacks._stage_upload(b"gene,S1\n", ".csv"))
    second = Path(callbacks._stage_upload(b"gene,S2\n", ".csv"))
    assert first.exists() and second.exists()
    assert first.parent == second.parent == callbacks._upload_dir()

    callbacks._discard_upload({"path": str(first)})
    assert not first.exists(), "the superseded upload is still on disk"
    assert second.exists(), "discarding one upload took out the other"

    callbacks._discard_upload({"path": str(second)})


def test_a_killed_servers_staging_dir_is_reaped_by_the_next_run():
    """Cleanup cannot depend on the process exiting cleanly.

    `atexit` does not run on SIGTERM (how a supervisor stops a server), SIGKILL,
    or a crash, and a signal handler is not available either because uploads
    arrive on request threads. So the directory is tagged with its owner's PID
    and reaped by a later run. A live owner's directory must survive that.
    """
    import os
    import tempfile

    from bridge_rna import callbacks

    tmp = Path(tempfile.gettempdir())
    prefix = callbacks._UPLOAD_DIR_PREFIX

    # A genuinely dead PID: run a process to completion and reap it, so the
    # kernel reports ProcessLookupError for it. PID 0 does not work as a
    # stand-in, because `os.kill(0, 0)` addresses the process group and
    # succeeds.
    finished = subprocess.Popen([sys.executable, "-c", "pass"])
    finished.wait()
    dead = Path(tempfile.mkdtemp(prefix=f"{prefix}{finished.pid}_", dir=str(tmp)))
    (dead / "upload_x.csv").write_text("gene,S1\n")
    alive = Path(tempfile.mkdtemp(prefix=f"{prefix}{os.getpid()}_", dir=str(tmp)))
    unrelated = Path(tempfile.mkdtemp(prefix=f"{prefix}notapid_", dir=str(tmp)))
    zero = Path(tempfile.mkdtemp(prefix=f"{prefix}0_", dir=str(tmp)))

    try:
        reaped = callbacks._sweep_abandoned_upload_dirs()
        assert dead in reaped and not dead.exists()
        assert alive.exists(), "the running process's own staging dir was reaped"
        assert unrelated.exists(), "an unparseable name was removed on a guess"
        assert zero.exists(), "PID 0 reached the liveness probe, which is a group"
    finally:
        for d in (dead, alive, unrelated, zero):
            shutil.rmtree(d, ignore_errors=True)


def test_discarding_an_upload_only_touches_the_apps_own_staging_dir(tmp_path):
    """A stale or malformed store must never make the app unlink someone's file."""
    from bridge_rna import callbacks

    bystander = tmp_path / "important.csv"
    bystander.write_text("gene,S1\n")
    for payload in ({"path": str(bystander)}, {"path": ""}, {}, None):
        callbacks._discard_upload(payload)
    assert bystander.exists()


def test_a_file_that_fails_to_parse_is_not_left_staged():
    """The rejection paths take the unusable file back off disk."""
    from bridge_rna import callbacks

    staged = Path(callbacks._stage_upload(b"gene_id\nENSMUSG00000000001\n", ".csv"))
    assert staged.exists()
    callbacks._discard_upload({"path": str(staged)})
    assert not staged.exists()


def test_the_osdr_study_block_is_omitted_for_an_uploaded_query(monkeypatch):
    """An uploaded sample has no OSDR study, so it must not claim a section.

    "Uploaded file" is already shown as the Study ID under Identity, so an
    "OSDR study" section repeats it, adds a title that can never fill, and
    sends a lookup for a study that does not exist.
    """
    from bridge_rna import panels
    from bridge_rna.payloads import _uploaded_query_series

    calls: list[str] = []
    monkeypatch.setattr(panels, "_fetch_osdr_study_summary",
                        lambda sid: calls.append(sid) or {})

    q = _uploaded_query_series("mysample.csv", "SampleA")
    assert panels._build_osdr_query_metadata_block(q) == []
    assert calls == [], f"an OSDR lookup was sent for {calls}"

    # A real accession still renders, and still asks OSDR about it.
    real = pd.Series({"study_id": "OSD-100"})
    assert panels._build_osdr_query_metadata_block(real) != []
    assert calls == ["OSD-100"]


def test_query_series_prefers_the_payload_then_falls_back():
    from bridge_rna import callbacks

    q = callbacks._query_series({"query": {"sample_id": "UPLOAD|x", "sample_name": "x"}})
    assert q["sample_id"] == "UPLOAD|x"
    # No query dict and an id the catalog does not have -> None (not a crash).
    assert callbacks._query_series({"sample_id": "OSD-999|nope"}) is None


# --- The serving-import invariant is unaffected -----------------------------

def test_retrieval_does_not_import_torch_at_module_scope():
    """The embedder is a subprocess; nothing torch-bearing enters the serving pkg."""
    tree = ast.parse((REPO / "bridge_rna" / "retrieval.py").read_text())
    roots: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    assert "torch" not in roots
    assert (REPO / "precompute" / "embed_upload.py").exists()


# --- End to end, when the model is present ----------------------------------

def _first_cached_sample_with_counts():
    """(sample_key, sample_name, counts_path, cached_vec) from the real cache, or None.

    Resolves the real artifacts through `bridge_rna.config` rather than through
    `manifold.paths`, because conftest repoints the manifold package at a
    synthetic corpus for the whole session. The eligible filter is inlined
    (mouse, counts present, spaceflight set) to avoid importing the corpus-path
    module that reads those patched paths.
    """
    from bridge_rna import config

    npy = config.ROOT / "cache" / "osdr_sample_embeddings.float32.npy"
    parquet = config.ROOT / "cache" / "osdr_metadata.parquet"
    tsv = Path(config.OSDR_METADATA_PATH)
    if not (npy.exists() and parquet.exists() and tsv.exists()):
        return None

    vecs = np.load(npy).astype(np.float32)
    keys = (pd.read_parquet(parquet, columns=["sample_key"])
            ["sample_key"].astype(str).tolist())
    k2i = {k: i for i, k in enumerate(keys)}

    meta = pd.read_csv(tsv, sep="\t")
    org = meta["study.characteristics.organism"].astype(str)
    meta = meta[org.str.contains("Mus musculus", case=False, na=False)]
    meta = meta[meta["counts_path"].notna()].copy()
    meta["sample_name"] = meta["id.sample name"].astype(str)
    meta["sample_key"] = meta["id.accession"].astype(str) + "|" + meta["sample_name"]

    sys.path.insert(0, str(REPO / "precompute"))
    from embed_osdr import _resolve_counts_path

    _, resolved = preflight_retrieval_requirements()
    osdr_dir = resolved["osdr_data_dir"]
    for _, row in meta.iterrows():
        sk = str(row["sample_key"])
        if sk not in k2i:
            continue
        cp = _resolve_counts_path(str(row["counts_path"]), osdr_dir)
        if cp.exists():
            return sk, str(row["sample_name"]), cp, vecs[k2i[sk]].reshape(-1)
    return None


@pytest.mark.skipif(not _HAVE_MODEL, reason="model checkpoint not available")
def test_live_upload_embedding_matches_the_cached_corpus_vector(tmp_path):
    """Embed a sample's own counts file live; it must reproduce its cached vector.

    This is the scientific gate: if the uploaded path preprocessed or encoded
    even slightly differently from the corpus build, cosine scores would not be
    comparable. Verified at cosine 1.0, max abs diff 0.0 on OSD-100.
    """
    picked = _first_cached_sample_with_counts()
    if picked is None:
        pytest.skip("real OSDR cache / counts not available")
    sk, sname, counts_path, cached = picked
    _, resolved = preflight_retrieval_requirements()

    out = tmp_path / "vec.npy"
    cmd = [
        sys.executable, str(REPO / "precompute" / "embed_upload.py"),
        "--counts", str(counts_path), "--out", str(out), "--sample", sname,
        "--checkpoint", str(resolved["checkpoint"]),
        "--orthologs", str(resolved["orthologs"]),
        "--canonical-genes", str(resolved["canonical_genes"]),
        "--mouse-exon-lengths", str(resolved["mouse_exon_lengths"]),
        "--device", "cpu",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stderr[-2000:]

    live = np.load(out).astype(np.float32).reshape(-1)
    cos = float(live @ cached / (np.linalg.norm(live) * np.linalg.norm(cached) + 1e-12))
    assert cos > 0.9999, f"live vs cached cosine {cos} for {sk}"


@pytest.mark.skipif(not _HAVE_STACK, reason="canonical genes / torch stack not available")
def test_gene_digest_gate_aborts_a_shuffled_gene_order(tmp_path):
    """Invariant 1: a different gene order must abort before any vector is written."""
    _, resolved = preflight_retrieval_requirements()
    genes = pd.read_csv(resolved["canonical_genes"])
    shuffled = genes.iloc[::-1].reset_index(drop=True)  # reversed -> different digest
    bad_genes = tmp_path / "canonical_reversed.csv"
    shuffled.to_csv(bad_genes, index=False)

    counts = tmp_path / "counts.csv"
    counts.write_text("gene,S1\nENSMUSG00000000001,5\nENSMUSG00000000002,9\n")
    out = tmp_path / "vec.npy"

    cmd = [
        sys.executable, str(REPO / "precompute" / "embed_upload.py"),
        "--counts", str(counts), "--out", str(out), "--sample", "S1",
        "--checkpoint", str(resolved["checkpoint"]),
        "--orthologs", str(resolved["orthologs"]),
        "--canonical-genes", str(bad_genes),
        "--mouse-exon-lengths", str(resolved["mouse_exon_lengths"]),
        "--device", "cpu",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    assert proc.returncode != 0
    assert "digest mismatch" in (proc.stdout + proc.stderr).lower()
    assert not out.exists()


# --- A file whose cells are words is refused in plain language ---------------
# Found in the UAT walk-through on 2026-11-02: a CSV of words passed the header
# check, reached the embed subprocess, and the banner showed its raw traceback
# line ("ValueError: could not convert string to float: 'with'").

_TEXT_CSV = "not,a,counts\nfile,with,text\n"


def test_a_column_of_text_is_named_in_a_plain_sentence():
    from bridge_rna.util import text_counts_reason

    df = pd.read_csv(pd.io.common.StringIO(_TEXT_CSV), index_col=0)
    reason = text_counts_reason("a", df["a"])
    assert "'a'" in reason and "'with'" in reason
    assert "Error" not in reason

    assert text_counts_reason("S1", pd.Series([5, 9, None])) == ""
    assert text_counts_reason("S1", pd.Series(["5", "9.5", "1e3"])) == ""


def test_the_upload_is_refused_when_it_is_loaded_not_when_it_is_searched(tmp_path):
    """The loader refuses the file, so Embed & search never becomes clickable for it."""
    from bridge_rna import callbacks

    bad = tmp_path / "words.csv"
    bad.write_text(_TEXT_CSV)
    with pytest.raises(ValueError, match="holds text where counts were expected"):
        callbacks._upload_columns(bad, ",")

    good = tmp_path / "counts.csv"
    good.write_text("gene,S1,S2\nENSMUSG00000000001,5,1\nENSMUSG00000000002,9,0\n")
    assert callbacks._upload_columns(good, ",") == ["S1", "S2"]

    annotated = tmp_path / "annotated.csv"
    annotated.write_text("gene,symbol,S1\nENSMUSG00000000001,Gnai3,5\nENSMUSG00000000002,Pbsn,9\n")
    assert callbacks._upload_columns(annotated, ",") == ["S1"]


def test_an_unexpected_embed_failure_never_shows_a_traceback_line(monkeypatch, tmp_path):
    """Only the script's own ABORT reasons are shown; anything else reads as a plain failure."""
    counts = tmp_path / "counts.csv"
    counts.write_text("gene,S1\nENSMUSG00000000001,5\n")
    monkeypatch.setattr(retrieval, "preflight_retrieval_requirements", lambda **_: (
        [], {k: tmp_path for k in ("checkpoint", "orthologs", "canonical_genes",
                                   "mouse_exon_lengths")}))
    trace = ("Traceback (most recent call last):\n  File \"x.py\", line 1\n"
             "ValueError: could not convert string to float: 'with'\n")
    monkeypatch.setattr(retrieval.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(
        a, 1, stdout="", stderr=trace))
    with pytest.raises(RetrievalError) as err:
        retrieval.embed_uploaded_counts(counts, "S1")
    assert "ValueError" not in str(err.value)
    assert str(err.value).startswith("Embedding the uploaded sample failed")
    assert "ValueError" in err.value.detail  # the full error stays behind Show details


@pytest.mark.skipif(not _HAVE_STACK, reason="canonical genes / torch stack not available")
def test_the_embed_script_refuses_text_counts_with_its_own_reason(tmp_path):
    _, resolved = preflight_retrieval_requirements()
    counts = tmp_path / "words.csv"
    counts.write_text(_TEXT_CSV)
    out = tmp_path / "vec.npy"
    cmd = [
        sys.executable, str(REPO / "precompute" / "embed_upload.py"),
        "--counts", str(counts), "--out", str(out), "--sample", "a",
        "--checkpoint", str(resolved["checkpoint"]),
        "--orthologs", str(resolved["orthologs"]),
        "--canonical-genes", str(resolved["canonical_genes"]),
        "--mouse-exon-lengths", str(resolved["mouse_exon_lengths"]),
        "--device", "cpu",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    assert proc.returncode != 0
    last = [ln for ln in (proc.stderr + proc.stdout).splitlines() if ln.strip()][-1]
    assert last.startswith("ABORT: ") and "holds text where counts were expected" in last
    assert not out.exists()


def test_true_and_false_are_words_not_counts():
    """pandas reads True/False as booleans, which would otherwise pass as 1 and 0."""
    from bridge_rna.util import text_counts_reason

    assert "'True'" in text_counts_reason("S1", pd.Series([True, False]))


def test_a_multiline_cell_is_quoted_on_one_short_line():
    """The banner shows the reason's first line, so the quoted cell must not break it."""
    from bridge_rna.util import text_counts_reason

    reason = text_counts_reason("S1", pd.Series(["bad\nvalue " + "x" * 200]))
    assert "\n" not in reason
    assert "'bad value" in reason and len(reason) < 260


def test_a_gzipped_tsv_is_read_as_tab_separated(tmp_path):
    """`counts.tsv.gz` used to be staged as `.gz` and parsed with commas."""
    import gzip

    from bridge_rna import callbacks
    from bridge_rna.util import counts_separator

    assert callbacks._upload_suffix("counts.tsv.gz") == ".tsv.gz"
    assert callbacks._upload_suffix("counts.csv.gz") == ".csv.gz"
    assert callbacks._upload_suffix("GLDS-100.counts.tsv") == ".tsv"
    assert callbacks._upload_suffix("noextension") == ".csv"
    assert counts_separator("upload_ab12.tsv.gz") == "\t"
    assert counts_separator("upload_ab12.csv.gz") == ","

    raw = gzip.compress(b"gene\tS1\tS2\nENSMUSG00000000001\t5\t1\n")
    staged = Path(callbacks._stage_upload(raw, callbacks._upload_suffix("counts.tsv.gz")))
    try:
        assert callbacks._upload_columns(staged, counts_separator(staged)) == ["S1", "S2"]
    finally:
        callbacks._discard_upload({"path": str(staged)})


def test_a_staged_upload_no_page_can_reach_is_reaped_after_its_ttl():
    """upload-store is page memory: a reloaded tab's staged file is unreachable.

    Before this, such a file stayed on disk until the server process exited.
    A search refreshes the clock, so a tab still using its upload keeps it.
    """
    import os
    import time

    from bridge_rna import callbacks

    old = Path(callbacks._stage_upload(b"gene,S1\n", ".csv"))
    used = Path(callbacks._stage_upload(b"gene,S2\n", ".csv"))
    past = time.time() - callbacks.STAGED_UPLOAD_TTL_S - 60
    os.utime(old, (past, past))
    os.utime(used, (past, past))
    assert callbacks._staged_upload_path({"path": str(used)}) == used.resolve()  # a search
    reaped = callbacks._reap_stale_uploads()
    assert old in reaped and not old.exists()
    assert used.exists()
    used.unlink()


def test_the_reaper_never_deletes_a_file_a_search_is_refreshing():
    """Codex: a reaper that read an old age could delete the file just after a
    search on another worker restarted its clock. Both now take one lock, so
    a reaper that has to wait sees the refreshed age."""
    import os
    import threading
    import time

    from bridge_rna import callbacks

    staged = Path(callbacks._stage_upload(b"gene,S1\n", ".csv"))
    past = time.time() - callbacks.STAGED_UPLOAD_TTL_S - 60
    os.utime(staged, (past, past))
    done = []
    with callbacks._staging_lock():  # a search is between its check and its refresh
        reaper = threading.Thread(target=lambda: done.append(callbacks._reap_stale_uploads()))
        reaper.start()
        reaper.join(0.3)
        assert reaper.is_alive(), "the reaper looked without the lock"
        os.utime(staged)  # the search's refresh
    reaper.join(5)
    assert done == [[]] and staged.exists()

    # And a search waits for a reaper the same way.
    with callbacks._staging_lock():
        search = threading.Thread(
            target=lambda: done.append(callbacks._staged_upload_path({"path": str(staged)})))
        search.start()
        search.join(0.3)
        assert search.is_alive(), "the search refreshed without the lock"
    search.join(5)
    assert done[-1] == staged.resolve()
    staged.unlink()


# --- a column with nothing in it is not a sample ------------------------------
#
# Reproduced 2026-12-17 in the browser: the blank upload template (gene IDs,
# empty count cells) passed every check, was embedded, and came back "finished"
# with five matches for a vector the model made out of nothing.

TEMPLATE = REPO / "examples" / "upload_template.csv"


def test_a_column_with_no_counts_is_named_in_a_plain_sentence():
    from bridge_rna.util import counts_column_reason

    assert "has no counts" in counts_column_reason("S1", pd.Series([None, None]))
    assert "has no counts" in counts_column_reason("S1", pd.Series([0, 0, None]))
    assert "negative" in counts_column_reason("S1", pd.Series([5, -1]))
    assert "infinite" in counts_column_reason("S1", pd.Series([5, np.inf]))
    # Empty cells beside real counts read as 0, as before.
    assert counts_column_reason("S1", pd.Series([5, None, 0])) == ""
    # On the first rows only, a run of zeros proves nothing.
    assert counts_column_reason("S1", pd.Series([0, 0]), complete=False) == ""
    assert "holds text" in counts_column_reason("S1", pd.Series(["Actb", "1"]))


def test_the_blank_template_is_refused_when_it_is_loaded():
    from bridge_rna import callbacks

    with pytest.raises(ValueError, match="'sample_1' has no counts"):
        callbacks._upload_columns(TEMPLATE, ",")


def test_a_long_file_is_not_refused_for_zeros_in_its_first_rows(tmp_path, monkeypatch):
    from bridge_rna import callbacks

    monkeypatch.setattr(callbacks, "UPLOAD_PREVIEW_ROWS", 2)
    sparse = tmp_path / "sparse.csv"
    sparse.write_text("gene,S1\nENSMUSG00000000001,0\nENSMUSG00000000002,0\n"
                      "ENSMUSG00000000003,7\n")
    assert callbacks._upload_columns(sparse, ",") == ["S1"]


def test_the_shipped_synthetic_example_loads_with_its_three_samples():
    from bridge_rna import callbacks

    path = REPO / "examples" / "synthetic_upload_example.csv"
    assert callbacks._upload_columns(path, ",") == [
        "synthetic_eye_A", "synthetic_eye_B", "synthetic_eye_C"]


def _run_embed_script(tmp_path, counts, sample):
    _, resolved = preflight_retrieval_requirements()
    out = tmp_path / "vec.npy"
    cmd = [
        sys.executable, str(REPO / "precompute" / "embed_upload.py"),
        "--counts", str(counts), "--out", str(out), "--sample", sample,
        "--checkpoint", str(resolved["checkpoint"]),
        "--orthologs", str(resolved["orthologs"]),
        "--canonical-genes", str(resolved["canonical_genes"]),
        "--mouse-exon-lengths", str(resolved["mouse_exon_lengths"]),
        "--device", "cpu",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    last = [ln for ln in (proc.stderr + proc.stdout).splitlines() if ln.strip()][-1]
    return proc.returncode, last, out


@pytest.mark.skipif(not _HAVE_STACK, reason="canonical genes / torch stack not available")
def test_the_embed_script_refuses_an_empty_column(tmp_path):
    code, last, out = _run_embed_script(tmp_path, TEMPLATE, "sample_1")
    assert code != 0 and last.startswith("ABORT: ") and "has no counts" in last
    assert not out.exists()


@pytest.mark.skipif(not _HAVE_STACK, reason="canonical genes / torch stack not available")
def test_the_embed_script_refuses_counts_only_on_genes_the_model_never_reads(tmp_path):
    """Mapped mouse genes outside the canonical 15,165: TPM would divide by 0."""
    from manifold.bridge_rna import load_bridge_rna_symbols

    sym = load_bridge_rna_symbols()
    _, resolved = preflight_retrieval_requirements()
    canonical = set(pd.read_csv(resolved["canonical_genes"])["gene_symbol"].astype(str))
    to_human, _ = sym["build_mouse_to_human_maps"](resolved["orthologs"],
                                                   resolved["mouse_exon_lengths"])
    outside = next(m for m, h in to_human.items() if h not in canonical)
    counts = tmp_path / "outside.csv"
    counts.write_text(f"gene,S1\n{outside},50\n")
    code, last, out = _run_embed_script(tmp_path, counts, "S1")
    assert code != 0 and "genes the model reads" in last
    assert not out.exists()
