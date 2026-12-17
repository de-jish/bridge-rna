"""Upload jobs: submission, the consumer, stages, cancellation, reuse, the payload.

The embedder and the scan are replaced with fakes where a test is about the
job machinery, so these run without torch or the 963 MB index. Where a test is
about the subprocess itself (stage lines, termination), a real child process
stands in for `embed_upload.py`. The real model, the real index and two app
processes are exercised end to end by `tests/e2e_upload_check.py`.
"""

from __future__ import annotations

import ast
import json
import signal
import stat
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from plotly.io.json import to_json_plotly

from bridge_rna import jobs as J
from bridge_rna import retrieval
from bridge_rna import upload_jobs as U
from bridge_rna.config import GENERIC_ENTREZ_EMAIL

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def jobs_dir(tmp_path, monkeypatch):
    root = tmp_path / "jobs"
    monkeypatch.setenv(U.JOBS_DIR_ENV, str(root))
    monkeypatch.setattr(U, "ensure_consumer", lambda: None)
    monkeypatch.setattr(U, "embedder_fingerprint", lambda: "fp")
    return root


@pytest.fixture
def staged(tmp_path):
    p = tmp_path / "upload_abc.csv"
    p.write_text("gene,S1,S2\nENSMUSG00000000001,5,7\n")
    return p


def _hits(n=4):
    return pd.DataFrame({
        "rank": range(1, n + 1),
        "gsm": [f"GSM{i}" for i in range(n)],
        "score": np.linspace(0.99, 0.9, n),
        "cosine": np.linspace(0.99, 0.9, n),
        "gse": ["GSE1"] * n,
        "title": ["t"] * n,
        "archs4_index": range(n),
        "tissue": [np.nan] + ["liver"] * (n - 1),
    })


class FakeRun:
    """Stand-ins for the embedder and the scan, recording how they were used."""

    def __init__(self, monkeypatch, *, embed=None):
        self.embeds = 0
        self.ranked_with = None

        def fake_embed(s, job, d, should_stop):
            self.embeds += 1
            for stage in U.EMBED_STAGES:
                s.set_stage(job.id, stage)
            if embed is not None:
                return embed(s, job, d, should_stop)
            vec = np.ones(512, dtype=np.float32)
            np.save(d / "vector.npy", vec)
            return vec

        def fake_rank(vec, topk, *, neighborhood_depth=None, scoring="cosine"):
            self.ranked_with = (vec.shape, topk, scoring)
            hits = _hits(topk)
            return retrieval.UploadRetrieval(hits, hits, [0.99, 0.98])

        monkeypatch.setattr(U, "_embed_with_progress", fake_embed)
        monkeypatch.setattr(retrieval, "rank_query_vector", fake_rank)


def _submit(staged, **over):
    kw = dict(filename="counts.csv", column="S1", topk=4, scoring="cosine",
              enrich=False, entrez_email="someone@nasa.gov")
    kw.update(over)
    return U.submit(staged, **kw)


def _run_next():
    s = U.store()
    job = s.claim_next(U.KIND)
    U.execute(s, job)
    return s.get(job.id)


# --- submission --------------------------------------------------------------


def test_submit_copies_the_file_privately_and_queues_without_running_anything(jobs_dir, staged):
    job = _submit(staged)
    assert job.status == J.QUEUED
    copied = U.store().job_dir(job.id) / job.params["input_name"]
    assert copied.read_bytes() == staged.read_bytes()
    assert stat.S_IMODE(copied.stat().st_mode) == 0o600
    assert staged.exists(), "the session keeps its own copy for another search"
    assert job.params["input_bytes"] == staged.stat().st_size


def test_submit_refuses_a_full_queue_and_a_nearly_full_disk(jobs_dir, staged, monkeypatch):
    monkeypatch.setattr(U, "MAX_ACTIVE", 2)
    _submit(staged)
    _submit(staged)
    with pytest.raises(U.SubmitError, match="already waiting"):
        _submit(staged)

    monkeypatch.setattr(U, "MAX_ACTIVE", 99)
    monkeypatch.setattr(U.shutil, "disk_usage", lambda p: type("U", (), {"free": 10})())
    with pytest.raises(U.SubmitError, match="low on disk"):
        _submit(staged)


def test_submit_refuses_a_file_that_is_gone(jobs_dir, tmp_path):
    with pytest.raises(U.SubmitError, match="no longer on the server"):
        _submit(tmp_path / "missing.csv")


# --- running a job -----------------------------------------------------------


def test_a_job_reports_its_real_stages_and_saves_the_exact_payload(jobs_dir, staged, monkeypatch):
    fake = FakeRun(monkeypatch)
    job = _submit(staged, topk=4)
    done = _run_next()
    assert done.status == J.SUCCEEDED, done.error_detail
    assert [k for k, _ in done.stages] == ["genes", "model", "encode", "rank", "save"]
    assert fake.ranked_with == ((512,), 4, "cosine")
    assert done.summary.startswith("Retrieved 4 hits by embedding the uploaded counts")

    d = U.store().job_dir(job.id)
    assert not (d / job.params["input_name"]).exists(), "the counts are deleted when done"
    assert (d / "vector.npy").exists() and (d / "result.json").exists()
    assert stat.S_IMODE((d / "result.json").stat().st_mode) == 0o600

    payload = U.load_result(job.id)
    assert payload["job_id"] == job.id
    assert payload["entrez_email"] == GENERIC_ENTREZ_EMAIL
    assert "someone@nasa.gov" not in (d / "result.json").read_text()


def test_the_saved_payload_matches_what_the_synchronous_search_built(jobs_dir):
    """The construction `run_uploaded_search` did inline before jobs, restated."""
    from bridge_rna.payloads import (_evidence_payload, _query_dict, _scoring_fields,
                                     _uploaded_query_series)

    hits, profile = _hits(5), [0.99, 0.5]
    query = _uploaded_query_series("counts.csv", "S1")
    before = {
        **_scoring_fields("cosine"),
        "sample_id": str(query["sample_id"]),
        "entrez_email": GENERIC_ENTREZ_EMAIL,
        "biopython_enabled": False,
        "mode": retrieval.UPLOAD_MODE,
        "hits": hits.to_dict(orient="records"),
        "score_profile": profile,
        "query": _query_dict(query),
        "neighborhood": _evidence_payload(hits, label="S1"),
    }
    payload, _ = U.build_upload_payload(
        "j" * 22, filename="counts.csv", column="S1", scoring="cosine", enriched=False,
        hits=hits, neighborhood=hits, profile=profile)
    assert payload.pop("job_id") == "j" * 22
    assert to_json_plotly(payload) == to_json_plotly(before)

    # And it survives the trip through result.json exactly as Dash would send it.
    path = jobs_dir / "r.json"
    jobs_dir.mkdir(parents=True, exist_ok=True)
    U._write_json_atomic(path, {"payload": payload})
    assert to_json_plotly(json.loads(path.read_text())["payload"]) == to_json_plotly(before)


def test_the_same_file_and_column_reuse_the_saved_vector(jobs_dir, staged, monkeypatch):
    fake = FakeRun(monkeypatch)
    _submit(staged, topk=4)
    assert _run_next().status == J.SUCCEEDED
    _submit(staged, topk=6, scoring="cosine")
    again = _run_next()
    assert again.status == J.SUCCEEDED
    assert fake.embeds == 1
    assert [k for k, _ in again.stages] == ["reuse", "rank", "save"]
    assert fake.ranked_with[1] == 6

    # Another column of the same file is a different sample: embedded afresh.
    _submit(staged, column="S2")
    assert [k for k, _ in _run_next().stages][0] == "genes"
    assert fake.embeds == 2


def test_a_changed_embedder_never_reuses_an_old_vector(jobs_dir, staged, monkeypatch):
    fake = FakeRun(monkeypatch)
    _submit(staged)
    _run_next()
    monkeypatch.setattr(U, "embedder_fingerprint", lambda: "a different checkpoint")
    _submit(staged)
    _run_next()
    assert fake.embeds == 2


def test_an_embed_failure_ends_the_job_with_its_sentence_and_detail(jobs_dir, staged, monkeypatch):
    def failing(s, job, d, should_stop):
        raise retrieval.upload_embed_failure(1, "Traceback...\nABORT: no genes mapped through the table.")

    FakeRun(monkeypatch, embed=failing)
    job = _submit(staged)
    done = _run_next()
    assert done.status == J.FAILED
    assert done.error == "no genes mapped through the table."
    assert "Traceback" in done.error_detail
    assert not (U.store().job_dir(job.id) / job.params["input_name"]).exists()


def test_an_unexpected_failure_still_ends_the_job_with_a_sentence(jobs_dir, staged, monkeypatch):
    def broken(s, job, d, should_stop):
        raise KeyError("surprise")

    FakeRun(monkeypatch, embed=broken)
    _submit(staged)
    done = _run_next()
    assert done.status == J.FAILED
    assert done.error.startswith("The search failed unexpectedly.")
    assert "KeyError" in done.error_detail


def test_a_cancel_during_the_embed_stops_before_ranking(jobs_dir, staged, monkeypatch):
    def cancel_midway(s, job, d, should_stop):
        s.request_cancel(job.id, job.cancel_secret)
        assert should_stop()
        raise U.Cancelled()

    fake = FakeRun(monkeypatch, embed=cancel_midway)
    job = _submit(staged)
    done = _run_next()
    assert done.status == J.CANCELLED
    assert fake.ranked_with is None
    assert not (U.store().job_dir(job.id) / job.params["input_name"]).exists()


# --- the embedder subprocess -------------------------------------------------


def _fake_embedder(monkeypatch, tmp_path, body: str):
    """Point the embed command at a small script standing in for embed_upload.py."""
    script = tmp_path / "fake_embed.py"
    script.write_text(textwrap.dedent(body))

    def command(counts, out, column=None, *, progress=False):
        return [sys.executable, str(script), str(out)]

    monkeypatch.setattr(retrieval, "upload_embed_command", command)


def _running_job(staged):
    job = _submit(staged)
    s = U.store()
    s.claim_next(U.KIND)
    return s, s.get(job.id)


def test_stage_lines_from_the_real_subprocess_reach_the_job(jobs_dir, staged, monkeypatch, tmp_path):
    _fake_embedder(monkeypatch, tmp_path, """
        import json, sys, time
        import numpy as np
        for stage in ("genes", "model", "encode"):
            print(json.dumps({"stage": stage}), flush=True)
            print("not a stage line", flush=True)
            time.sleep(0.3)
        np.save(sys.argv[1], np.full(512, 0.5, dtype=np.float32))
        print(json.dumps({"ok": True}), flush=True)
    """)
    s, job = _running_job(staged)
    vec = U._embed_with_progress(s, job, s.job_dir(job.id), lambda: False)
    assert vec.shape == (512,)
    assert [k for k, _ in s.get(job.id).stages] == ["genes", "model", "encode"]
    assert (s.job_dir(job.id) / "vector.npy").exists()
    assert not (s.job_dir(job.id) / "vector.tmp.npy").exists()


def test_cancelling_terminates_the_embed_subprocess(jobs_dir, staged, monkeypatch, tmp_path):
    marker = tmp_path / "still-running"
    _fake_embedder(monkeypatch, tmp_path, f"""
        import json, time, pathlib
        print(json.dumps({{"stage": "encode"}}), flush=True)
        for _ in range(200):
            pathlib.Path({str(marker)!r}).write_text("alive")
            time.sleep(0.05)
    """)
    s, job = _running_job(staged)
    calls = {"n": 0}

    def stop_after_a_moment():
        calls["n"] += 1
        return calls["n"] > 4

    with pytest.raises(U.Cancelled):
        U._embed_with_progress(s, job, s.job_dir(job.id), stop_after_a_moment)
    marker.unlink()
    import time
    time.sleep(0.4)
    assert not marker.exists(), "the embedder kept running after the cancel"


def test_a_vector_of_the_wrong_shape_is_refused(jobs_dir, staged, monkeypatch, tmp_path):
    _fake_embedder(monkeypatch, tmp_path, """
        import sys
        import numpy as np
        np.save(sys.argv[1], np.zeros(3, dtype=np.float32))
    """)
    s, job = _running_job(staged)
    with pytest.raises(ValueError, match="512-d"):
        U._embed_with_progress(s, job, s.job_dir(job.id), lambda: False)


def test_a_failing_embed_subprocess_reports_its_abort_line(jobs_dir, staged, monkeypatch, tmp_path):
    _fake_embedder(monkeypatch, tmp_path, """
        raise SystemExit("ABORT: the counts file has no sample columns.")
    """)
    s, job = _running_job(staged)
    with pytest.raises(retrieval.RetrievalError) as info:
        U._embed_with_progress(s, job, s.job_dir(job.id), lambda: False)
    assert str(info.value) == "the counts file has no sample columns."


# --- the consumer ------------------------------------------------------------


def test_the_consumer_works_the_whole_queue_in_order_then_exits(jobs_dir, staged, monkeypatch):
    FakeRun(monkeypatch)
    ids = [_submit(staged, column=c).id for c in ("S1", "S2", "S1")]
    previous = signal.getsignal(signal.SIGTERM)
    try:
        assert U.consume() == 0
    finally:
        signal.signal(signal.SIGTERM, previous)
    s = U.store()
    done = [s.get(i) for i in ids]
    assert [j.status for j in done] == [J.SUCCEEDED] * 3
    assert done[0].started_at <= done[1].started_at <= done[2].started_at
    assert not s.consumer_alive()


def test_a_consumer_finds_another_already_working_and_leaves(jobs_dir, staged, monkeypatch):
    FakeRun(monkeypatch)
    job = _submit(staged)
    s = U.store()
    with s.consumer_lock() as got:
        assert got
        previous = signal.getsignal(signal.SIGTERM)
        try:
            assert U.consume() == 0
        finally:
            signal.signal(signal.SIGTERM, previous)
    assert s.get(job.id).status == J.QUEUED


def test_snapshot_says_what_the_card_shows(jobs_dir, staged, monkeypatch):
    FakeRun(monkeypatch)
    assert U.snapshot("z" * 22)["status"] == "missing"
    first = _submit(staged)
    second = _submit(staged)
    snap = U.snapshot(second.id)
    assert snap["status"] == J.QUEUED and snap["ahead"] == 1
    assert snap["filename"] == "counts.csv" and snap["column"] == "S1"
    assert "entrez_email" not in json.dumps(snap) and "someone@nasa.gov" not in json.dumps(snap)
    assert snap["typical"] is None

    for _ in range(2):
        _run_next()
    for _ in range(2):
        _submit(staged)
        _run_next()
    done = U.snapshot(first.id)
    assert done["status"] == J.SUCCEEDED
    assert [st["key"] for st in done["stages"]] == ["genes", "model", "encode", "rank", "save"]
    assert all(st["seconds"] >= 0 for st in done["stages"])
    assert done["expires_at"] > done["created_at"]
    assert U.typical_seconds() is not None  # four successes now


def test_a_poll_starts_a_consumer_for_a_job_nobody_is_working_on(jobs_dir, staged, monkeypatch):
    started = []
    monkeypatch.setattr(U, "ensure_consumer", lambda: started.append(True))
    job = _submit(staged)
    started.clear()
    U.snapshot(job.id)
    assert started == [True]


# --- the fingerprint covers what decides the vector --------------------------


def test_the_fingerprint_lists_every_repository_module_the_embedder_imports():
    """A file that changes the vector but is missing here would let a stale
    vector be reused after a deploy. Walk embed_upload.py's imports, and the
    model modules `manifold.bridge_rna` loads, and require each to be listed."""
    listed = {REPO / p for p in U.EMBEDDER_SOURCES} | {REPO / p for p in U.BRIDGE_RNA_SOURCES}
    seen: set[Path] = set()
    todo = [REPO / "precompute" / "embed_upload.py"]
    while todo:
        path = todo.pop()
        if path in seen:
            continue
        seen.add(path)
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
                names = [node.module]
            for name in names:
                for candidate in (REPO / (name.replace(".", "/") + ".py"),):
                    if candidate.exists():
                        todo.append(candidate)
    assert seen - listed == set(), f"not fingerprinted: {sorted(map(str, seen - listed))}"


def test_a_slow_stage_is_cancelled_while_it_runs():
    """Enrichment has no cancel hook of its own; the stage still stops promptly."""
    import threading
    import time

    release = threading.Event()
    cancel = {"now": False}

    def slow():
        release.wait(30)
        return "late"

    threading.Timer(0.3, lambda: cancel.update(now=True)).start()
    t0 = time.monotonic()
    with pytest.raises(U.Cancelled):
        U._cancellable(slow, lambda: cancel["now"], poll_s=0.05)
    assert time.monotonic() - t0 < 2
    release.set()
    assert U._cancellable(lambda x: x * 2, lambda: False, 21) == 42
    with pytest.raises(ZeroDivisionError):
        U._cancellable(lambda: 1 / 0, lambda: False)
