"""The durable job store: ids, ordering, the consumer lock, recovery, retention.

The lock tests use real processes, because the whole point of the lock is what
the kernel does when a process dies, and that cannot be simulated in-process.
"""

from __future__ import annotations

import os
import signal
import stat
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path

import pytest

from bridge_rna import jobs as J

REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def store(tmp_path):
    return J.JobStore(tmp_path / "jobs")


def _enqueue(store, kind="upload", **params):
    job_id, d = store.new_job_dir()
    return store.enqueue(job_id, kind, params)


def test_a_job_id_is_a_128_bit_token_and_nothing_else_is_accepted(store):
    job = _enqueue(store)
    assert J.valid_job_id(job.id) and len(job.id) == 22
    for bad in ("", "../../etc/passwd", "a" * 21, "a" * 23, job.id + "/", None, 42,
                "abc$defghijklmnopqrstu"):
        assert not J.valid_job_id(bad)
        assert store.get(bad) is None
    with pytest.raises(ValueError):
        store.job_dir("../escape")


def test_job_files_are_private_to_the_server_user(store):
    job = _enqueue(store)
    assert stat.S_IMODE(store.root.stat().st_mode) == 0o700
    assert stat.S_IMODE(store.job_dir(job.id).stat().st_mode) == 0o700
    assert stat.S_IMODE(store.db_path.stat().st_mode) == 0o600


def test_jobs_are_claimed_oldest_first_and_report_how_many_are_ahead(store):
    a, b, c = (_enqueue(store) for _ in range(3))
    assert [store.ahead_of(j) for j in (a, b, c)] == [0, 1, 2]
    first = store.claim_next("upload")
    assert first.id == a.id and first.status == J.RUNNING and first.attempts == 1
    # The running job still counts as ahead of everything queued.
    assert store.ahead_of(store.get(b.id)) == 1
    assert store.ahead_of(store.get(c.id)) == 2
    assert store.claim_next("other-kind") is None


def test_stages_are_recorded_in_order_once_each_and_only_while_running(store):
    job = _enqueue(store)
    store.set_stage(job.id, "genes")  # not running yet: ignored
    assert store.get(job.id).stages == []
    store.claim_next("upload")
    for stage in ("genes", "genes", "model", "encode"):
        store.set_stage(job.id, stage)
    got = store.get(job.id)
    assert [k for k, _ in got.stages] == ["genes", "model", "encode"]
    assert got.stage == "encode"
    times = [t for _, t in got.stages]
    assert times == sorted(times)


def test_finish_never_overwrites_a_final_state(store):
    job = _enqueue(store)
    store.claim_next("upload")
    assert store.finish(job.id, J.SUCCEEDED, summary="done")
    assert not store.finish(job.id, J.FAILED, error="late writer")
    got = store.get(job.id)
    assert got.status == J.SUCCEEDED and got.error == "" and got.stage == ""
    with pytest.raises(ValueError):
        store.finish(job.id, J.RUNNING)


def test_cancelling_needs_the_submitters_secret(store):
    job = _enqueue(store)
    assert not store.request_cancel(job.id, "")
    assert not store.request_cancel(job.id, "x" * 22)
    assert store.get(job.id).status == J.QUEUED


def test_a_queued_job_is_cancelled_at_once_and_a_running_one_is_asked_to_stop(store):
    queued = _enqueue(store)
    running = _enqueue(store)
    assert store.request_cancel(queued.id, queued.cancel_secret)
    assert store.get(queued.id).status == J.CANCELLED
    assert store.claim_next("upload").id == running.id
    assert store.request_cancel(running.id, running.cancel_secret)
    got = store.get(running.id)
    assert got.status == J.RUNNING and got.cancel_requested
    store.finish(running.id, J.CANCELLED)
    assert not store.request_cancel(running.id, running.cancel_secret)


def test_concurrent_claims_never_hand_one_job_to_two_claimants(store):
    jobs = [_enqueue(store) for _ in range(30)]
    claimed: list[str] = []
    lock = threading.Lock()

    def worker():
        while (job := J.JobStore(store.root).claim_next("upload")) is not None:
            with lock:
                claimed.append(job.id)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(claimed) == sorted(j.id for j in jobs)
    assert len(claimed) == len(set(claimed))


def _hold_lock_in_a_child(root: Path) -> subprocess.Popen:
    """A separate process that takes the consumer lock and then just sleeps."""
    code = textwrap.dedent(f"""
        import sys, time
        sys.path.insert(0, {str(REPO)!r})
        from bridge_rna.jobs import JobStore
        with JobStore({str(root)!r}).consumer_lock() as got:
            print("held" if got else "refused", flush=True)
            time.sleep(60)
    """)
    proc = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True)
    assert proc.stdout.readline().strip() == "held"
    return proc


def test_the_consumer_lock_is_visible_across_processes_and_dies_with_its_holder(store):
    store._ensure()
    assert not store.consumer_alive()
    holder = _hold_lock_in_a_child(store.root)
    try:
        assert store.consumer_alive()
        with store.consumer_lock() as got:
            assert not got  # a second consumer is refused
    finally:
        holder.send_signal(signal.SIGKILL)  # no cleanup code runs at all
        holder.wait()
    assert not store.consumer_alive()
    with store.consumer_lock() as got:
        assert got


def test_a_job_left_running_by_a_dead_consumer_is_requeued_then_failed(store):
    job = _enqueue(store)
    store.claim_next("upload")
    store.set_stage(job.id, "encode")
    # The consumer died here. A new one, holding the lock, reclaims it.
    assert store.reclaim_orphans("upload") == [job.id]
    again = store.get(job.id)
    assert again.status == J.QUEUED and again.stage == "" and again.attempts == 1
    assert store.claim_next("upload").attempts == 2
    assert store.reclaim_orphans("upload") == [job.id]
    lost = store.get(job.id)
    assert lost.status == J.FAILED and lost.error == J.LOST_TWICE


def test_a_requeued_job_keeps_its_place_in_line(store):
    first = _enqueue(store)
    store.claim_next("upload")
    second = _enqueue(store)
    store.reclaim_orphans("upload")
    assert store.claim_next("upload").id == first.id
    assert store.ahead_of(store.get(second.id)) == 1


def test_retention_removes_old_finished_jobs_and_never_an_active_one(store):
    old_done = _enqueue(store)
    store.claim_next("upload")
    store.finish(old_done.id, J.SUCCEEDED)
    recent_done = _enqueue(store)
    store.claim_next("upload")
    store.finish(recent_done.id, J.FAILED)
    old_queued = _enqueue(store)
    with store._transaction() as con:
        con.execute("UPDATE jobs SET finished_at=finished_at-1000 WHERE id=?", (old_done.id,))
        con.execute("UPDATE jobs SET created_at=created_at-1000 WHERE id=?", (old_queued.id,))
    # A directory whose submission never reached the table.
    stray = store.root / ("o" * 22)
    stray.mkdir()
    os.utime(stray, (time.time() - 1000, time.time() - 1000))

    swept = store.sweep(older_than_s=500)
    assert set(swept) == {old_done.id, stray.name}
    assert store.get(old_done.id) is None and not store.job_dir(old_done.id).exists()
    assert not stray.exists()
    assert store.get(recent_done.id) is not None
    assert store.get(old_queued.id).status == J.QUEUED


def test_recent_durations_are_measured_from_succeeded_jobs_only(store):
    for status in (J.SUCCEEDED, J.FAILED, J.SUCCEEDED):
        job = _enqueue(store)
        store.claim_next("upload")
        store.finish(job.id, status)
    assert len(store.recent_durations("upload")) == 2
    assert all(d >= 0 for d in store.recent_durations("upload"))


# --- a final job keeps only what a success keeps -----------------------------


def _with_files(store, job, names=("input.csv", "embed.err", "vector.npy", "result.json")):
    d = store.job_dir(job.id)
    for n in names:
        (d / n).write_text("x")
    return d


def test_a_job_that_fails_after_two_lost_consumers_keeps_nothing(store):
    job = _enqueue(store)
    d = _with_files(store, job)
    for _ in range(J.MAX_ATTEMPTS):
        store.claim_next("upload")
        store.reclaim_orphans("upload")
    assert store.get(job.id).status == J.FAILED
    assert list(d.iterdir()) == []


def test_a_retry_starts_its_stage_history_over(store):
    job = _enqueue(store)
    store.claim_next("upload")
    store.set_stage(job.id, "genes")
    store.reclaim_orphans("upload")
    store.claim_next("upload")
    again = store.get(job.id)
    assert again.stages == [] and again.stage == ""
    store.set_stage(job.id, "genes")
    again = store.get(job.id)
    assert again.stage == "genes" and [k for k, _ in again.stages] == ["genes"]


def test_success_keeps_only_the_result_and_the_vector(store):
    job = _enqueue(store)
    store.claim_next("upload")
    d = _with_files(store, job)
    assert store.finish(job.id, J.SUCCEEDED)
    assert sorted(f.name for f in d.iterdir()) == sorted(J.KEPT_ON_SUCCESS)


def test_success_is_refused_once_a_cancel_was_accepted(store):
    job = _enqueue(store)
    store.claim_next("upload")
    assert store.request_cancel(job.id, job.cancel_secret)
    assert not store.finish(job.id, J.SUCCEEDED)
    assert store.finish(job.id, J.CANCELLED)


def test_scrub_finished_catches_what_a_crash_left(store):
    job = _enqueue(store)
    store.claim_next("upload")
    store.finish(job.id, J.CANCELLED)
    d = _with_files(store, job)     # as if a dying consumer wrote after the fact
    store.scrub_finished("upload")
    assert list(d.iterdir()) == []


def test_concurrent_first_use_of_a_store_never_fails(tmp_path):
    """Several workers opening a fresh store at once, while WAL sidecars come
    and go, must all succeed."""
    root = tmp_path / "jobs"
    errors, barrier = [], threading.Barrier(12)

    def open_and_use():
        barrier.wait()
        try:
            s = J.JobStore(root)
            _enqueue(s)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=open_and_use) for _ in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []


def test_ownership_is_proved_by_the_cancel_secret_not_the_id(store):
    s = store
    a, b = _enqueue(s), _enqueue(s)
    assert s.owned({a.id: a.cancel_secret, b.id: "wrong"}) == [a.id]
    assert s.owned({a.id: ""}) == [] and s.owned([a.id]) == [] and s.owned(None) == []
    assert s.owned({"../etc": "x"}) == []
