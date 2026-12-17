"""A durable job queue: SQLite rows, one directory per job, one consumer lock.

This is the whole of what "a background job" means in this app, and it knows
nothing about uploads (`upload_jobs` is the one kind of job there is). It exists
because the serving app is two Gunicorn worker processes started by hand, with
no broker and no second supervised process: a poll can land on either worker,
and a job has to outlive the request, the tab, and a restart of Gunicorn.
`docs/upload-jobs.md` records why that rules out Celery and the alternatives.

Three properties carry the design.

**State lives in SQLite, never in a process.** Any worker, the consumer and any
test read the same rows. WAL mode and a busy timeout let them do it at once,
and every read-then-write is one `BEGIN IMMEDIATE` transaction.

**Exactly one consumer works the queue, and it proves it is alive by holding a
lock.** The consumer takes an exclusive `flock` on `consumer.lock` for its whole
life and exits when the queue is empty. The kernel drops that lock the moment
the process dies, however it dies, so "is anyone working the queue?" is one
non-blocking lock attempt. Only the lock holder ever repairs a job a dead
consumer left behind, so two processes can never recover the same job, and
`deploy/apply.py` takes the same lock to wait for in-flight work before it
changes any file.

**The id is the access control.** There are no accounts, so a job's link is a
capability: 128 random bits, validated against `JOB_ID_RE` before it reaches a
query or a path. Cancelling takes a second, separate secret that only the
submitting session holds, so a shared link can be read but not cancelled.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import re
import secrets
import shutil
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

QUEUED = "queued"
RUNNING = "running"
SUCCEEDED = "succeeded"
FAILED = "failed"
CANCELLED = "cancelled"
ACTIVE = (QUEUED, RUNNING)
FINAL = (SUCCEEDED, FAILED, CANCELLED)

# token_urlsafe(16) is 16 random bytes in unpadded base64url: always 22 chars.
JOB_ID_RE = re.compile(r"[A-Za-z0-9_-]{22}")

# A job whose consumer dies is retried once. The second loss is reported
# rather than retried, because a job that kills its consumer twice will most
# likely do it a third time (an input that exhausts memory, say), and a loop of
# silent restarts is worse than a sentence.
MAX_ATTEMPTS = 2

LOST_TWICE = ("The server stopped while this search was running, twice. "
              "Upload the file again to retry.")

CONSUMER_LOCK = "consumer.lock"

#: The only files a job keeps once it is over, and only if it succeeded: the
#: result its link reopens and the vector a re-run of the same file reuses.
#: Everything else in a job's directory - above all the uploaded counts - is
#: deleted the moment the job is final, whichever way it ended.
KEPT_ON_SUCCESS = ("result.json", "vector.npy")


class QueueFull(Exception):
    """`enqueue` refused: as many jobs of the kind are active as are allowed."""

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id               TEXT PRIMARY KEY,
    kind             TEXT NOT NULL,
    status           TEXT NOT NULL,
    stage            TEXT NOT NULL DEFAULT '',
    stages           TEXT NOT NULL DEFAULT '[]',
    params           TEXT NOT NULL DEFAULT '{}',
    cancel_secret    TEXT NOT NULL,
    summary          TEXT NOT NULL DEFAULT '',
    error            TEXT NOT NULL DEFAULT '',
    error_detail     TEXT NOT NULL DEFAULT '',
    created_at       REAL NOT NULL,
    started_at       REAL,
    finished_at      REAL,
    attempts         INTEGER NOT NULL DEFAULT 0,
    cancel_requested INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS jobs_queue ON jobs(kind, status, created_at, id);
"""


def valid_job_id(value: Any) -> bool:
    return isinstance(value, str) and JOB_ID_RE.fullmatch(value) is not None


@dataclass(frozen=True)
class Job:
    id: str
    kind: str
    status: str
    stage: str
    stages: list[tuple[str, float]]
    params: dict[str, Any]
    cancel_secret: str
    summary: str
    error: str
    error_detail: str
    created_at: float
    started_at: float | None
    finished_at: float | None
    attempts: int
    cancel_requested: bool

    @property
    def active(self) -> bool:
        return self.status in ACTIVE

    @property
    def final(self) -> bool:
        return self.status in FINAL


def _row_to_job(row: sqlite3.Row) -> Job:
    return Job(
        id=row["id"], kind=row["kind"], status=row["status"], stage=row["stage"],
        stages=[(str(k), float(t)) for k, t in json.loads(row["stages"] or "[]")],
        params=json.loads(row["params"] or "{}"), cancel_secret=row["cancel_secret"],
        summary=row["summary"], error=row["error"], error_detail=row["error_detail"],
        created_at=row["created_at"], started_at=row["started_at"],
        finished_at=row["finished_at"], attempts=int(row["attempts"]),
        cancel_requested=bool(row["cancel_requested"]),
    )


class JobStore:
    """The job table, the per-job directories and the consumer lock, under one root.

    Every method opens its own short-lived connection. A `sqlite3.Connection`
    may not cross threads, and Dash serves callbacks from four threads per
    worker. Filesystem work stays outside write transactions, so a slow disk
    never holds the database's single write lock.
    """

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.db_path = self.root / "jobs.sqlite3"
        self._ensured = False

    # --- plumbing ----------------------------------------------------------

    def _ensure(self) -> None:
        if self._ensured:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        os.chmod(self.root, 0o700)  # it holds researchers' unpublished counts
        # Switching a new database to WAL takes an exclusive lock, and SQLite
        # can answer a concurrent switch with "database is locked" without
        # consulting the busy timeout. WAL is stored in the file, so it is set
        # once, here, by one process at a time, never on every connection.
        fd = os.open(self.root / ".init.lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            with self._connect() as con:
                con.execute("PRAGMA journal_mode=WAL")
                con.executescript(_SCHEMA)
        finally:
            os.close(fd)
        for suffix in ("", "-wal", "-shm"):
            # A sibling process closing the last connection can remove a
            # sidecar between any check and the chmod, so just try it.
            with contextlib.suppress(FileNotFoundError):
                os.chmod(str(self.db_path) + suffix, 0o600)
        self._ensured = True

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        con = sqlite3.connect(self.db_path, timeout=15.0, isolation_level=None)
        try:
            con.row_factory = sqlite3.Row
            con.execute("PRAGMA busy_timeout=15000")
            con.execute("PRAGMA synchronous=NORMAL")
            yield con
        finally:
            con.close()

    @contextlib.contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        """A write transaction that takes SQLite's write lock up front.

        `BEGIN IMMEDIATE` makes a read-then-write (claiming the next job,
        finishing only a job that is still active) atomic across processes.
        """
        self._ensure()
        with self._connect() as con:
            con.execute("BEGIN IMMEDIATE")
            try:
                yield con
            except BaseException:
                con.execute("ROLLBACK")
                raise
            con.execute("COMMIT")

    def job_dir(self, job_id: str) -> Path:
        if not valid_job_id(job_id):
            raise ValueError("invalid job id")
        return self.root / job_id

    # --- creating and reading ----------------------------------------------

    def new_job_dir(self) -> tuple[str, Path]:
        """Reserve an id and its private directory, before any row exists.

        The caller fills the directory (copies the input) and only then calls
        `enqueue`, so a consumer can never claim a job whose input is still
        being written.
        """
        self._ensure()
        while True:
            job_id = secrets.token_urlsafe(16)
            d = self.job_dir(job_id)
            try:
                d.mkdir(mode=0o700)
                return job_id, d
            except FileExistsError:  # 2**-128; looped rather than assumed
                continue

    def enqueue(self, job_id: str, kind: str, params: dict[str, Any],
                max_active: int | None = None) -> Job:
        """Queue a job. With `max_active`, refuse (QueueFull) inside the same
        transaction that inserts, so two workers cannot both take the last slot.
        """
        with self._transaction() as con:
            if max_active is not None:
                (n,) = con.execute("SELECT COUNT(*) FROM jobs WHERE kind=? AND status IN (?,?)",
                                   (kind, *ACTIVE)).fetchone()
                if n >= max_active:
                    raise QueueFull(n)
            con.execute(
                "INSERT INTO jobs (id, kind, status, params, cancel_secret, created_at) "
                "VALUES (?,?,?,?,?,?)",
                (job_id, kind, QUEUED, json.dumps(params), secrets.token_urlsafe(16),
                 time.time()),
            )
        job = self.get(job_id)
        assert job is not None
        return job

    def get(self, job_id: str) -> Job | None:
        if not valid_job_id(job_id):
            return None
        self._ensure()
        with self._connect() as con:
            row = con.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
        return _row_to_job(row) if row else None

    def ahead_of(self, job: Job) -> int:
        """How many jobs of this kind will start before this queued one."""
        if job.status != QUEUED:
            return 0
        with self._connect() as con:
            (n,) = con.execute(
                "SELECT COUNT(*) FROM jobs WHERE kind=? AND id<>? AND "
                "(status=? OR (status=? AND (created_at<? OR (created_at=? AND id<?))))",
                (job.kind, job.id, RUNNING, QUEUED, job.created_at, job.created_at, job.id),
            ).fetchone()
        return int(n)

    def count_active(self, kind: str) -> int:
        self._ensure()
        with self._connect() as con:
            (n,) = con.execute("SELECT COUNT(*) FROM jobs WHERE kind=? AND status IN (?,?)",
                               (kind, *ACTIVE)).fetchone()
        return int(n)

    def has_queued(self, kind: str) -> bool:
        self._ensure()
        with self._connect() as con:
            row = con.execute("SELECT 1 FROM jobs WHERE kind=? AND status=? LIMIT 1",
                              (kind, QUEUED)).fetchone()
        return row is not None

    def recent_durations(self, kind: str, limit: int = 20,
                         like: dict[str, Any] | None = None) -> list[float]:
        """Wall-clock seconds of the most recent successful jobs of a kind.

        `like` keeps only jobs whose params carry those values, so a search that
        fetches GEO records for ten minutes is not timed against ones that do not.
        """
        self._ensure()
        with self._connect() as con:
            rows = con.execute(
                "SELECT finished_at - started_at, params FROM jobs WHERE kind=? AND status=? "
                "AND started_at IS NOT NULL AND finished_at IS NOT NULL "
                "ORDER BY finished_at DESC LIMIT ?",
                (kind, SUCCEEDED, limit * 5 if like else limit),
            ).fetchall()
        out = []
        for seconds, params in rows:
            if like:
                p = json.loads(params or "{}")
                if any(p.get(k) != v for k, v in like.items()):
                    continue
            out.append(float(seconds))
        return out[:limit]

    def find_succeeded(self, kind: str, key: str, value: str) -> list[Job]:
        """Succeeded jobs of a kind whose params[key] equals value, newest first."""
        self._ensure()
        with self._connect() as con:
            rows = con.execute(
                "SELECT * FROM jobs WHERE kind=? AND status=? "
                "AND json_extract(params, '$.' || ?) = ? ORDER BY finished_at DESC",
                (kind, SUCCEEDED, key, value),
            ).fetchall()
        return [_row_to_job(r) for r in rows]

    # --- the consumer lock -------------------------------------------------

    @contextlib.contextmanager
    def consumer_lock(self, wait_s: float = 0.0) -> Iterator[bool]:
        """Try to become the consumer (or, for `apply.py`, to exclude one).

        Yields whether the lock was taken; it is held until the block exits.
        The descriptor is opened non-inheritable (Python's default since PEP
        446) and every subprocess is started with `close_fds`, so no child can
        carry the lock past the consumer's death and make it look alive.
        """
        self._ensure()
        fd = os.open(self.root / CONSUMER_LOCK, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            deadline = time.monotonic() + wait_s
            while True:
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        yield False
                        return
                    time.sleep(0.05)
            yield True
        finally:
            os.close(fd)  # closing the descriptor releases the flock

    def consumer_alive(self) -> bool:
        """Whether some process holds the consumer lock right now."""
        with self.consumer_lock() as got:
            return not got

    # --- the consumer's side (call only while holding the consumer lock) ---

    def reclaim_orphans(self, kind: str) -> list[str]:
        """Repair jobs a dead consumer left `running`.

        Called by a consumer that has just taken the lock, which proves no
        other consumer exists, so every `running` job of the kind is an orphan.
        Each goes back to the queue, keeping its place, while it has attempts
        left, and fails with a sentence after that.
        """
        with self._transaction() as con:
            rows = con.execute("SELECT id, attempts FROM jobs WHERE kind=? AND status=?",
                               (kind, RUNNING)).fetchall()
            now = time.time()
            failed = []
            for r in rows:
                if r["attempts"] >= MAX_ATTEMPTS:
                    con.execute("UPDATE jobs SET status=?, stage='', finished_at=?, error=? "
                                "WHERE id=?", (FAILED, now, LOST_TWICE, r["id"]))
                    failed.append(r["id"])
                else:
                    # The retry starts its stage history over: the lost
                    # attempt's stages would otherwise read as finished.
                    con.execute("UPDATE jobs SET status=?, stage='', stages='[]' WHERE id=?",
                                (QUEUED, r["id"]))
        for job_id in failed:
            self.scrub(job_id)
        return [r["id"] for r in rows]

    def claim_next(self, kind: str) -> Job | None:
        """Take the oldest queued job of a kind and mark it running.

        A queued job whose cancel was requested is closed here instead, so a
        cancel never has to wait for its turn.
        """
        while True:
            with self._transaction() as con:
                row = con.execute(
                    "SELECT id, cancel_requested FROM jobs WHERE kind=? AND status=? "
                    "ORDER BY created_at, id LIMIT 1", (kind, QUEUED)).fetchone()
                if row is None:
                    return None
                job_id, cancelled, now = row["id"], bool(row["cancel_requested"]), time.time()
                if cancelled:
                    con.execute("UPDATE jobs SET status=?, finished_at=? WHERE id=?",
                                (CANCELLED, now, job_id))
                else:
                    con.execute(
                        "UPDATE jobs SET status=?, started_at=COALESCE(started_at, ?), "
                        "attempts=attempts+1 WHERE id=?", (RUNNING, now, job_id))
            if cancelled:
                self.scrub(job_id)  # outside the transaction: no file work inside one
                continue
            return self.get(job_id)

    def set_stage(self, job_id: str, stage: str) -> None:
        """Enter a stage. Stages are appended, so each one's duration is recoverable."""
        with self._transaction() as con:
            row = con.execute("SELECT stage, stages, status FROM jobs WHERE id=?",
                              (job_id,)).fetchone()
            if row is None or row["status"] != RUNNING or row["stage"] == stage:
                return
            stages = json.loads(row["stages"] or "[]")
            stages.append([stage, time.time()])
            con.execute("UPDATE jobs SET stage=?, stages=? WHERE id=?",
                        (stage, json.dumps(stages), job_id))

    def cancel_requested(self, job_id: str) -> bool:
        job = self.get(job_id)
        return bool(job and job.cancel_requested)

    def finish(self, job_id: str, status: str, *, summary: str = "",
               error: str = "", error_detail: str = "") -> bool:
        """Record a final state, but only for a job that is still active.

        Returns False when the job was already final, so a stale writer (a
        consumer that outlived a reclaim) can never overwrite a newer outcome.
        Success is also refused once a cancel was requested: a cancel the
        submitter was told was accepted must never end in a shareable result.
        Every final state but success leaves nothing behind (`scrub`).
        """
        if status not in FINAL:
            raise ValueError(f"not a final status: {status}")
        guard = " AND cancel_requested=0" if status == SUCCEEDED else ""
        with self._transaction() as con:
            cur = con.execute(
                "UPDATE jobs SET status=?, stage='', finished_at=?, summary=?, error=?, "
                "error_detail=? WHERE id=? AND status IN (?,?)" + guard,
                (status, time.time(), summary, error, error_detail[-20000:], job_id, *ACTIVE),
            )
            done = cur.rowcount == 1
        if done:
            self.scrub(job_id)
        return done

    # --- the app's side ----------------------------------------------------

    def owned(self, claims: Any) -> list[str]:
        """The job ids in `claims` ({id: cancel secret}) whose secret is right.

        The cancel secret is the only proof that a browser submitted a job;
        an id alone is a read capability anyone sent the link holds.
        """
        if not isinstance(claims, dict):
            return []
        wanted = {j: c for j, c in claims.items()
                  if valid_job_id(j) and isinstance(c, str) and c}
        if not wanted:
            return []
        marks = ",".join("?" * len(wanted))
        self._ensure()
        with self._connect() as con:
            rows = con.execute(f"SELECT id, cancel_secret FROM jobs WHERE id IN ({marks})",
                               list(wanted)).fetchall()
        return [r["id"] for r in rows
                if secrets.compare_digest(r["cancel_secret"], wanted[r["id"]])]

    def request_cancel(self, job_id: str, secret: str) -> bool:
        """Ask the consumer to stop a job. Needs the secret only the submitter holds."""
        if not valid_job_id(job_id) or not isinstance(secret, str) or not secret:
            return False
        with self._transaction() as con:
            row = con.execute("SELECT cancel_secret FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None or not secrets.compare_digest(row["cancel_secret"], secret):
                return False
            # A queued job has nothing running yet, so it ends here and now;
            # a running one is stopped by the consumer, which checks the flag.
            cur = con.execute("UPDATE jobs SET status=?, finished_at=? WHERE id=? AND status=?",
                              (CANCELLED, time.time(), job_id, QUEUED))
            ended_now = cur.rowcount == 1
            if not ended_now:
                cur = con.execute("UPDATE jobs SET cancel_requested=1 WHERE id=? AND status=?",
                                  (job_id, RUNNING))
                if cur.rowcount != 1:
                    return False
        if ended_now:
            self.scrub(job_id)
        return True

    def scrub(self, job_id: str) -> None:
        """Delete what a final job must not keep. A no-op for an active job.

        A succeeded job keeps `KEPT_ON_SUCCESS`; any other ending keeps
        nothing, so a cancelled or failed job's card can truthfully say that
        nothing was saved.
        """
        job = self.get(job_id)
        if job is None or not job.final:
            return
        keep = KEPT_ON_SUCCESS if job.status == SUCCEEDED else ()
        d = self.job_dir(job_id)
        try:
            entries = list(d.iterdir())
        except OSError:
            return
        for f in entries:
            if f.name in keep:
                continue
            if f.is_dir() and not f.is_symlink():
                shutil.rmtree(f, ignore_errors=True)
            else:
                with contextlib.suppress(OSError):
                    f.unlink()

    def scrub_finished(self, kind: str) -> list[str]:
        """Scrub every final job of a kind: the catch-all after any crash."""
        self._ensure()
        with self._connect() as con:
            ids = [r["id"] for r in con.execute(
                "SELECT id FROM jobs WHERE kind=? AND status IN (?,?,?)", (kind, *FINAL))]
        for job_id in ids:
            self.scrub(job_id)
        return ids

    def update_params(self, job_id: str, changes: dict[str, Any]) -> None:
        with self._transaction() as con:
            row = con.execute("SELECT params FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                return
            params = {**json.loads(row["params"] or "{}"), **changes}
            con.execute("UPDATE jobs SET params=? WHERE id=?", (json.dumps(params), job_id))

    def sweep(self, older_than_s: float) -> list[str]:
        """Delete finished jobs older than the retention window, rows and files.

        An active job is never swept. A job directory with no row (a
        submission that failed between reserving its directory and enqueuing
        it) is removed once it is as old as the window.
        """
        self._ensure()
        cutoff = time.time() - older_than_s
        with self._transaction() as con:
            rows = con.execute(
                "SELECT id FROM jobs WHERE status IN (?,?,?) AND COALESCE(finished_at, created_at) < ?",
                (*FINAL, cutoff)).fetchall()
            ids = [r["id"] for r in rows]
            con.executemany("DELETE FROM jobs WHERE id=?", [(i,) for i in ids])
            known = {r["id"] for r in con.execute("SELECT id FROM jobs").fetchall()}
        for job_id in ids:
            shutil.rmtree(self.job_dir(job_id), ignore_errors=True)
        for d in self.root.iterdir():
            if (d.is_dir() and valid_job_id(d.name) and d.name not in known
                    and d.stat().st_mtime < cutoff):
                shutil.rmtree(d, ignore_errors=True)
                ids.append(d.name)
        return ids
