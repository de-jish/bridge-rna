"""Upload search as a durable job: submit, consume, report stages, keep the result.

An uploaded counts file is the one query the corpus never embedded, so its
vector is computed on the spot: about 13 s of embedding and a few seconds of
ranking on this Mac, more on the server. This module turns that work into a
job with a link (`/?job=<id>`) that keeps running when the tab is closed and
can be reopened later, on any machine. Design, measurements and the rejected
alternatives (Celery among them): `docs/upload-jobs.md`.

Two kinds of process run this file.

- **A Gunicorn worker** calls `submit` (copy the staged file into a private job
  directory, enqueue, make sure a consumer exists) and `snapshot` (what a poll
  shows). Neither blocks on the embedding.
- **The consumer** is `python -m bridge_rna.upload_jobs consume`, started on
  demand by `ensure_consumer`. It forks once so it is nobody's child, holds the
  store's consumer lock, works the queue oldest first, one job at a time, and
  exits when the queue is empty. Nothing supervises it and nothing has to.

The consumer never imports torch: it shells out to `embed_upload.py` exactly as
the synchronous path did, which keeps the serving app's no-torch invariant.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
from functools import lru_cache
from pathlib import Path
from statistics import median
from typing import Any, Callable

from . import jobs as J
from .config import GENERIC_ENTREZ_EMAIL, ROOT

KIND = "upload"

# Where jobs live. `.runtime/` is where `wsgi.py` already keeps the server's
# temp directory: outside every shipped path, never touched by `apply.py`.
JOBS_DIR_ENV = "BRIDGE_RNA_JOBS_DIR"
DEFAULT_JOBS_DIR = ROOT / ".runtime" / "jobs"

RETENTION_DAYS = float(os.environ.get("BRIDGE_RNA_JOB_RETENTION_DAYS", "7"))
RETENTION_S = RETENTION_DAYS * 86400

# More than this many searches waiting or running means something is wrong
# (or someone is flooding the server); refusing says so instead of queueing
# an hour of work behind it.
MAX_ACTIVE = 20

# Refuse a submission that would leave the disk nearly full: a job needs its
# input copy, the embedder's scratch, and the result.
MIN_FREE_BYTES = 2 * 1024**3

# The same ceiling the synchronous path gave the embed subprocess.
EMBED_TIMEOUT_S = 600

# GEO and PubMed enrichment makes several NCBI round trips per match, so at
# k=1,000 with NCBI slow it could hold the only consumer for hours. Past this
# the job stops asking, keeps what it has, and says so in its summary.
ENRICH_LIMIT_S = 600

# A consumer that fails to start would otherwise be relaunched by every poll
# of every tab; one attempt per this many seconds is enough.
LAUNCH_BACKOFF_S = 15.0

# Typical duration is shown only once it rests on this many real runs.
TYPICAL_MIN_RUNS = 3

# The stages a job can report, in the order they run. Labels are what the
# card says; the embedder reports the first three itself (`--progress`).
STAGE_LABELS: dict[str, str] = {
    "genes": "Reading counts and mapping genes",
    "model": "Loading the model",
    "encode": "Embedding the sample",
    "reuse": "Reusing this file's embedding",
    "rank": "Ranking the reference samples",
    "enrich": "Fetching GEO and PubMed records",
    "save": "Saving the result",
}
EMBED_STAGES = ("genes", "model", "encode")


class SubmitError(Exception):
    """A submission the server refused, with the sentence to show."""


class Cancelled(Exception):
    """The submitter asked the consumer to stop this job."""


# --- the store ---------------------------------------------------------------


def jobs_root() -> Path:
    """The jobs directory.

    A shipped release (one with `ship.json`, as `wsgi.py` detects it) always
    uses `.runtime/jobs` and ignores the override: that is the one place
    `deploy/apply.py` takes the consumer lock before replacing code, and the
    shell that runs apply need not share Gunicorn's environment. The override
    is for tests and development. A relative one is read from the repo root.
    """
    if (ROOT / "ship.json").is_file():
        return DEFAULT_JOBS_DIR
    p = Path(os.environ.get(JOBS_DIR_ENV) or DEFAULT_JOBS_DIR)
    return p if p.is_absolute() else ROOT / p


@lru_cache(maxsize=8)
def _store_for(root: str) -> J.JobStore:
    return J.JobStore(root)


def store() -> J.JobStore:
    return _store_for(str(jobs_root()))


# --- submitting --------------------------------------------------------------


def _copy_private(src: Path, dest: Path) -> tuple[str, int]:
    """Copy a file to a new 0600 file, returning its SHA-256 and size."""
    h = hashlib.sha256()
    size = 0
    fd = os.open(dest, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with open(src, "rb") as fin, os.fdopen(fd, "wb") as fout:
        for block in iter(lambda: fin.read(1024 * 1024), b""):
            h.update(block)
            size += len(block)
            fout.write(block)
        fout.flush()
        os.fsync(fout.fileno())
    return h.hexdigest(), size


def submit(staged_path: str | Path, *, filename: str, column: str, topk: int,
           scoring: str, enrich: bool, entrez_email: str,
           reuse_from: dict[str, str] | None = None) -> J.Job:
    """Queue an uploaded file for embedding and ranking; never blocks on either.

    The staged file is copied, not moved: the session keeps its own copy so
    the same upload can be searched again with another k or scoring. The job
    is enqueued only after its input is fully written, so a consumer can never
    claim a half-copied file.

    `reuse_from` is {job id: cancel secret} for the jobs this tab submitted.
    A saved vector is reused only from a job whose secret is right, so a
    stranger, even one sent a job's link, cannot learn from the stage list
    whether a file of theirs is the one someone else searched.
    """
    s = store()
    s.sweep(RETENTION_S)
    # Before the capacity check: if the queue is full because its consumer
    # died, refusing without starting one would leave it full for good.
    ensure_consumer()
    if s.count_active(KIND) >= MAX_ACTIVE:
        raise SubmitError(_QUEUE_FULL)
    src = Path(staged_path)
    try:
        need = src.stat().st_size * 2 + MIN_FREE_BYTES
        if shutil.disk_usage(s.root).free < need:
            raise SubmitError("The server is low on disk space, so the upload "
                              "was not queued. Try again later.")
    except FileNotFoundError:
        raise SubmitError("The uploaded file is no longer on the server. "
                          "Upload it again.") from None
    job_id, d = s.new_job_dir()
    suffix = "".join(src.suffixes[-2:]) if src.name.endswith(".gz") else src.suffix
    input_name = "input" + (suffix or ".csv")
    try:
        sha, size = _copy_private(src, d / input_name)
    except OSError as exc:
        shutil.rmtree(d, ignore_errors=True)
        raise SubmitError("The upload could not be saved on the server: "
                          f"{exc.strerror or exc}.") from None
    params = {
        "filename": filename,
        "column": column,
        "topk": int(topk),
        "scoring": scoring,
        "enrich": bool(enrich),
        # Kept server-side for the NCBI requests; never put in the result,
        # which anyone holding the link can read.
        "entrez_email": entrez_email,
        "input_name": input_name,
        "input_sha256": sha,
        "input_bytes": size,
        "reuse_from": s.owned(reuse_from)[:MAX_ACTIVE],
    }
    try:
        # The count is checked again inside the insert's transaction: two
        # workers that both passed the check above cannot both take the slot.
        job = s.enqueue(job_id, KIND, params, max_active=MAX_ACTIVE)
    except J.QueueFull:
        shutil.rmtree(d, ignore_errors=True)
        raise SubmitError(_QUEUE_FULL) from None
    ensure_consumer()
    return job


_QUEUE_FULL = (f"{MAX_ACTIVE} uploaded searches are already waiting on this server. "
               "Try again in a few minutes.")


LAUNCH_STAMP = "consumer.launched"


def _launch_settled(s: J.JobStore) -> None:
    with contextlib.suppress(FileNotFoundError):
        (s.root / LAUNCH_STAMP).unlink()


def ensure_consumer() -> bool:
    """Start a consumer unless one is already working the queue. Never raises.

    Two callers racing here may both start one; the second fails to take the
    lock and exits at once, so the race costs a process start, not a
    duplicated job. A launch leaves a stamp that the consumer removes as soon
    as it reaches the lock, so the stamp outlives only a launch still starting
    or one that never arrived; while it is younger than `LAUNCH_BACKOFF_S` no
    second launch is made, so a broken consumer is not relaunched by every
    poll of every tab. A failure is logged and never fails the request that
    asked: a job already in the table must still reach its submitter.
    Returns whether a consumer was started.
    """
    s = store()
    try:
        # Any active job, not only a queued one: a job a dead consumer left
        # `running` needs a new consumer to reclaim it.
        if s.consumer_alive() or not s.count_active(KIND):
            return False
        stamp = s.root / LAUNCH_STAMP
        try:
            if time.time() - stamp.stat().st_mtime < LAUNCH_BACKOFF_S:
                return False
        except FileNotFoundError:
            pass
        stamp.touch(mode=0o600)
        os.utime(stamp)
        log_path = s.root / "consumer.log"
        if log_path.exists() and log_path.stat().st_size > 5 * 1024**2:
            log_path.unlink()
        log_fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        try:
            env = {**os.environ, JOBS_DIR_ENV: str(s.root)}
            launcher = subprocess.Popen(
                [sys.executable, "-m", "bridge_rna.upload_jobs", "consume"],
                cwd=str(ROOT), env=env, stdin=subprocess.DEVNULL, stdout=log_fd,
                stderr=subprocess.STDOUT, close_fds=True, start_new_session=True,
            )
        finally:
            os.close(log_fd)
        # The launcher forks the real consumer and exits immediately; waiting
        # on it here is what keeps it from lingering as this worker's zombie.
        code = launcher.wait(timeout=30)
        if code != 0:
            print(f"[upload_jobs] consumer launcher exited {code}; see {log_path}",
                  file=sys.stderr, flush=True)
            return False
        return True
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"[upload_jobs] could not start a consumer: {exc!r}", file=sys.stderr, flush=True)
        return False


# --- what a poll sees --------------------------------------------------------


def typical_seconds(enrich: bool = False) -> float | None:
    """The median wall time of recent searches of the same shape.

    GEO and PubMed enrichment can add up to ENRICH_LIMIT_S, so jobs with it and
    without it are never pooled: a 23 s median told an enriched search at
    1,000 matches it was "taking longer than usual" for ten minutes.
    """
    durations = store().recent_durations(KIND, like={"enrich": bool(enrich)})
    return median(durations) if len(durations) >= TYPICAL_MIN_RUNS else None


def snapshot(job_id: str) -> dict[str, Any]:
    """Everything the job card shows, as plain JSON, read in one place.

    Also the poll's repair step: a job that is waiting with no consumer alive
    (the server restarted, or a launch failed) gets one.
    """
    s = store()
    job = s.get(job_id)
    if job is None or job.kind != KIND:
        return {"id": job_id, "status": "missing"}
    if _expired(job):
        # Past its retention a result is gone, whether or not a sweep has run
        # since: nobody else may have submitted anything to trigger one.
        s.sweep(RETENTION_S)
        return {"id": job_id, "status": "missing"}
    if job.active and not s.consumer_alive():
        ensure_consumer()
        job = s.get(job_id) or job
    now = time.time()
    stages = []
    for i, (key, began) in enumerate(job.stages):
        ended = job.stages[i + 1][1] if i + 1 < len(job.stages) else (job.finished_at or now)
        stages.append({"key": key, "label": STAGE_LABELS.get(key, key),
                       "seconds": round(max(ended - began, 0.0), 1)})
    p = job.params
    return {
        "id": job.id,
        "status": job.status,
        "stage": job.stage,
        "stages": stages,
        "ahead": s.ahead_of(job),
        "elapsed": round((job.finished_at or now) - (job.started_at or job.created_at), 1),
        "waited": round((job.started_at or now) - job.created_at, 1),
        "typical": typical_seconds(bool(p.get("enrich"))),
        "enrich_limit": ENRICH_LIMIT_S,
        "filename": p.get("filename", ""),
        "column": p.get("column", ""),
        "topk": p.get("topk"),
        "enrich": bool(p.get("enrich")),
        "summary": job.summary,
        "error": job.error,
        "error_detail": job.error_detail,
        "cancel_requested": job.cancel_requested,
        "created_at": job.created_at,
        "expires_at": (job.finished_at + RETENTION_S) if job.finished_at else None,
    }


def _expired(job: J.Job, now: float | None = None) -> bool:
    return bool(job.final and job.finished_at
                and (time.time() if now is None else now) > job.finished_at + RETENTION_S)


def load_result(job_id: str) -> dict[str, Any] | None:
    """The hits-store payload a succeeded job saved, or None (gone or expired)."""
    s = store()
    job = s.get(job_id)
    if job is None or job.status != J.SUCCEEDED or _expired(job):
        return None
    try:
        with open(s.job_dir(job_id) / "result.json", encoding="utf-8") as f:
            return json.load(f)["payload"]
    except (OSError, ValueError, KeyError):
        return None


# --- the result payload ------------------------------------------------------


def build_upload_payload(job_id: str, *, filename: str, column: str, scoring: str,
                         enriched: bool, hits, neighborhood, profile,
                         reused: bool = False, enrich_note: str = "") -> tuple[dict, str]:
    """The hits-store payload and banner sentence for an uploaded search.

    The same construction `run_uploaded_search` did inline before jobs, so the
    map, table, CSV and AI summary read an uploaded result exactly as before.
    Two fields differ on purpose: `job_id`, so the page knows which job a
    stored result came from, and `entrez_email`, which is the generic address
    rather than the submitter's, because anyone holding the link reads this.
    """
    from .payloads import (UPLOAD_REUSED, _evidence_payload, _query_dict,
                           _retrieval_phrase, _scoring_fields, _scoring_note,
                           _uploaded_query_series)
    from .retrieval import UPLOAD_MODE
    from .util import _safe_str

    query = _uploaded_query_series(filename, column)
    message = (
        f"Retrieved {len(hits):,} hits "
        f"{_retrieval_phrase(UPLOAD_REUSED if reused else UPLOAD_MODE)}"
        + (", plus GEO and PubMed enrichment." if enriched else ".")
        + (f" {enrich_note}" if enrich_note else "")
        + _scoring_note(scoring, scoring)
    )
    payload = {
        **_scoring_fields(scoring),
        "sample_id": _safe_str(query["sample_id"]),
        "entrez_email": GENERIC_ENTREZ_EMAIL,
        "biopython_enabled": bool(enriched),
        "mode": UPLOAD_MODE,
        "hits": hits.to_dict(orient="records"),
        "score_profile": profile,
        "query": _query_dict(query),
        "neighborhood": _evidence_payload(neighborhood, label=column),
        "job_id": job_id,
    }
    return payload, message


def _write_json_atomic(path: Path, value: Any) -> None:
    """Publish a file whole or not at all: write beside it, fsync, rename."""
    from plotly.io.json import to_json_plotly

    tmp = path.with_name(path.name + ".tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        # Dash's own encoder, so numpy values and NaN serialize exactly as they
        # would have in a callback response.
        f.write(to_json_plotly(value))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


# --- embedding, with stages and a way to stop --------------------------------


# Everything whose content decides what vector a counts file becomes. A saved
# vector is reused only while all of these are byte-identical to when it was
# made; `tests/test_upload_jobs.py` checks the two lists cover every
# repository module `embed_upload.py` imports.
EMBEDDER_SOURCES = (
    "precompute/embed_upload.py",
    "manifold/bridge_rna.py",
    "manifold/paths.py",
    "bridge_rna/util.py",
)
# The Bridge RNA model code `manifold.bridge_rna` imports, which lives under
# BRIDGE_RNA_ROOT (this repository unless the environment says otherwise).
BRIDGE_RNA_SOURCES = (
    "generate_archs4_embeddings.py",
    "demo_osdr_top5.py",
    "slim_performer_model.py",
    "numerator_and_denominator.py",
)


def _file_sha256(path: Path, cache: dict[str, str]) -> str:
    """Content hash, cached by file identity so the 547 MB checkpoint is read once."""
    st = path.stat()
    ident = f"{path.resolve()}|{st.st_size}|{st.st_mtime_ns}|{st.st_ino}"
    if ident not in cache:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
                h.update(block)
        cache[ident] = h.hexdigest()
    return cache[ident]


def embedder_fingerprint() -> str:
    """One hash over the embedder's code, its reference files and the checkpoint.

    Every candidate location of each reference file is hashed, not only the
    one preflight would pick: picking imports the model module, and so torch,
    which the consumer must not pay for just to decide whether a vector can be
    reused. Hashing a superset only means any change at all invalidates.
    """
    from . import preflight as P

    cache_path = store().root / "fingerprints.json"
    try:
        cache = json.loads(cache_path.read_text())
    except (OSError, ValueError):
        cache = {}
    from manifold.paths import BRIDGE_RNA_ROOT

    files = [ROOT / rel for rel in EMBEDDER_SOURCES]
    files += [BRIDGE_RNA_ROOT / rel for rel in BRIDGE_RNA_SOURCES]
    files += [*P.CHECKPOINT_CANDIDATES, *P.ORTHOLOG_CANDIDATES,
              *P.CANONICAL_GENE_CANDIDATES, *P.EXON_LENGTH_CANDIDATES]
    h = hashlib.sha256()
    for f in files:
        h.update(str(f.name).encode())
        h.update(_file_sha256(f, cache).encode() if f.exists() else b"absent")
    try:
        _write_json_atomic(cache_path, cache)
    except OSError:
        pass  # only a cache
    return h.hexdigest()


def _validated_vector(vec) -> Any:
    import numpy as np

    vec = np.asarray(vec, dtype=np.float32).reshape(-1)
    if vec.shape != (512,) or not np.isfinite(vec).all() or not np.any(vec):
        raise ValueError(f"not a usable 512-d embedding (shape {vec.shape})")
    return vec


def _reusable_vector(s: J.JobStore, key: str, allowed: list[str] | tuple[str, ...]):
    """A saved vector for this file, column and embedder, from an allowed job.

    `allowed` is the submitting browser's own earlier jobs. Reusing a stranger's
    vector would be scientifically identical, but the stage list would tell the
    submitter that someone else had searched the same file.
    """
    import numpy as np

    allowed = set(allowed)
    for earlier in s.find_succeeded(KIND, "vector_key", key):
        if earlier.id not in allowed:
            continue
        try:
            return _validated_vector(np.load(s.job_dir(earlier.id) / "vector.npy"))
        except (OSError, ValueError):
            continue
    return None


def _die_with_parent() -> None:  # pragma: no cover - runs in the child on Linux
    """Linux only: have the kernel stop the embedder if the consumer dies.

    Without it, a consumer killed mid-encode leaves the embedder running
    beside its replacement. macOS has no equivalent; there the orphan simply
    finishes its one encode and exits.
    """
    if sys.platform.startswith("linux"):
        import ctypes

        PR_SET_PDEATHSIG = 1
        ctypes.CDLL("libc.so.6", use_errno=True).prctl(PR_SET_PDEATHSIG, signal.SIGTERM)


def _embed_with_progress(s: J.JobStore, job: J.Job, d: Path,
                         should_stop: Callable[[], bool]):
    """Run the embedder, forwarding its stage lines and honouring a cancel."""
    import numpy as np

    from .retrieval import upload_embed_command, upload_embed_failure

    out_vec = d / "vector.npy"
    cmd = upload_embed_command(d / job.params["input_name"], d / "vector.tmp.npy",
                               job.params.get("column"), progress=True)
    out_path, err_path = d / "embed.out", d / "embed.err"
    with open(out_path, "wb") as out_f, open(err_path, "wb") as err_f:
        proc = subprocess.Popen(cmd, cwd=str(ROOT), stdin=subprocess.DEVNULL,
                                stdout=out_f, stderr=err_f, close_fds=True,
                                preexec_fn=_die_with_parent)
    began = time.monotonic()
    seen = 0
    try:
        while True:
            done = proc.poll() is not None
            # Stage lines go to a file, not a pipe: nothing can block on a full
            # pipe buffer, and a cancel is noticed within a quarter second.
            with open(out_path, "rb") as f:
                f.seek(seen)
                chunk = f.read()
            complete = chunk[: chunk.rfind(b"\n") + 1]
            seen += len(complete)
            for line in complete.decode(errors="replace").splitlines():
                try:
                    stage = json.loads(line).get("stage")
                except (ValueError, AttributeError):
                    continue
                if stage in EMBED_STAGES:
                    s.set_stage(job.id, stage)
            if done:
                break
            if should_stop():
                raise Cancelled()
            if time.monotonic() - began > EMBED_TIMEOUT_S:
                from .retrieval import RetrievalError
                raise RetrievalError(
                    f"Embedding took longer than {EMBED_TIMEOUT_S // 60} minutes and was stopped.")
            time.sleep(0.25)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    tmp_vec = d / "vector.tmp.npy"
    if proc.returncode != 0 or not tmp_vec.exists():
        output = err_path.read_text(errors="replace") or out_path.read_text(errors="replace")
        raise upload_embed_failure(proc.returncode, output)
    vec = _validated_vector(np.load(tmp_vec))
    os.replace(tmp_vec, out_vec)
    return vec


# --- the consumer ------------------------------------------------------------


def _check(should_stop: Callable[[], bool]) -> None:
    if should_stop():
        raise Cancelled()


def _cancellable(fn, is_cancelled, *args, poll_s: float = 0.25, **kwargs):
    """Run `fn(*args)` on a daemon thread, returning its result unless cancelled.

    GEO and PubMed enrichment makes one network round trip per hit, minutes at
    k=1,000, and has no hook to stop it between requests. Rather than thread a
    cancel flag through `geo.py`, the stage runs beside the consumer, which
    keeps checking for a cancel; a cancelled stage's thread is abandoned and
    its result discarded, and it dies with the consumer when the queue empties.
    """
    import threading

    box: dict[str, Any] = {}

    def run():
        try:
            box["value"] = fn(*args, **kwargs)
        except BaseException as exc:  # noqa: BLE001 - re-raised on the consumer's thread
            box["error"] = exc

    worker = threading.Thread(target=run, daemon=True, name="upload-job-stage")
    worker.start()
    while worker.is_alive():
        worker.join(poll_s)
        if worker.is_alive():
            _check(is_cancelled)
    if "error" in box:
        raise box["error"]
    return box["value"]


def execute(s: J.JobStore, job: J.Job) -> None:
    """Run one claimed job to a final state. Never raises for a job's own failure."""
    import numpy as np

    from .geo import _enrich_hits_from_ncbi_eutils
    from .retrieval import RetrievalError, rank_query_vector
    from .util import _last_nonempty_line, _safe_str

    d = s.job_dir(job.id)
    p = job.params
    should_stop = lambda: s.cancel_requested(job.id)  # noqa: E731
    try:
        key = f"{p['input_sha256']}:{p.get('column', '')}:{embedder_fingerprint()}"
        s.update_params(job.id, {"vector_key": key})
        vec = _reusable_vector(s, key, p.get("reuse_from") or ())
        reused = vec is not None
        if reused:
            s.set_stage(job.id, "reuse")
            np.save(d / "vector.npy", vec)
        else:
            s.set_stage(job.id, "genes")
            vec = _embed_with_progress(s, job, d, should_stop)
        _check(should_stop)
        s.set_stage(job.id, "rank")
        ranked = rank_query_vector(vec, int(p["topk"]), scoring=p["scoring"])
        hits = ranked.hits
        email = _safe_str(p.get("entrez_email"))
        enriched = bool(p.get("enrich") and email)
        enrich_note = ""
        if enriched:
            _check(should_stop)
            s.set_stage(job.id, "enrich")
            deadline = time.monotonic() + ENRICH_LIMIT_S
            ran_out = []

            def stop_enriching() -> bool:
                if should_stop():
                    return True
                if time.monotonic() > deadline:
                    ran_out.append(True)
                    return True
                return False

            # The loop checks stop_enriching between matches, so a cancel also
            # stops the NCBI requests; the thread is only the backstop that
            # lets the job end while one request is still in flight.
            hits = _cancellable(_enrich_hits_from_ncbi_eutils, should_stop, hits, email,
                                should_stop=stop_enriching)
            if ran_out:
                enrich_note = (f"GEO and PubMed records stopped after {ENRICH_LIMIT_S // 60} "
                               "minutes, so some matches are shown without them.")
        _check(should_stop)
        s.set_stage(job.id, "save")
        payload, message = build_upload_payload(
            job.id, filename=p.get("filename", ""), column=p.get("column", ""),
            scoring=p["scoring"], enriched=enriched, hits=hits,
            neighborhood=ranked.neighborhood, profile=ranked.profile,
            reused=reused, enrich_note=enrich_note)
        _write_json_atomic(d / "result.json", {"payload": payload, "message": message})
        if not s.finish(job.id, J.SUCCEEDED, summary=message):
            # A cancel arrived after the last check: it was accepted, so it
            # wins over the result just written (`finish` scrubs that file).
            s.finish(job.id, J.CANCELLED)
    except Cancelled:
        s.finish(job.id, J.CANCELLED)
    except RetrievalError as exc:
        detail = getattr(exc, "detail", "") or _safe_str(exc)
        s.finish(job.id, J.FAILED,
                 error=_last_nonempty_line(_safe_str(exc)) or "Embedding the uploaded sample failed.",
                 error_detail=detail)
    except OSError as exc:
        import errno
        sentence = ("The server ran out of disk space while running this search."
                    if exc.errno == errno.ENOSPC else
                    "The search failed while reading or writing its files. "
                    "Show details has the full error.")
        s.finish(job.id, J.FAILED, error=sentence, error_detail=traceback.format_exc())
    except Exception:  # noqa: BLE001 - every failure must end the job with a sentence
        s.finish(job.id, J.FAILED,
                 error="The search failed unexpectedly. Show details has the full error.",
                 error_detail=traceback.format_exc())
    finally:
        # The counts are a researcher's unpublished data: once the job is over
        # only a success's vector and result are kept (`jobs.KEPT_ON_SUCCESS`).
        # A no-op while the job is still active (a consumer being stopped).
        s.scrub(job.id)


def consume() -> int:
    """Work the queue until it is empty, as the only consumer, then exit."""
    s = store()

    def _terminate(signum, frame):  # pragma: no cover - exercised by tests via a subprocess
        # Unwinds through execute()'s finally blocks, which stop the embedder.
        # The job stays `running` and the next consumer reclaims it.
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, _terminate)
    while True:
        with s.consumer_lock(wait_s=2.0) as got:
            # This launch arrived (or lost to a consumer already working):
            # either way it is no longer in flight, so the backoff in
            # `ensure_consumer` must not hold back the next one. Left in
            # place, a consumer that finished in under LAUNCH_BACKOFF_S
            # stranded a job submitted just after it exited.
            _launch_settled(s)
            if not got:
                return 0
            for orphan in s.reclaim_orphans(KIND):
                print(f"[upload_jobs] reclaimed {orphan} from a consumer that died", flush=True)
            s.sweep(RETENTION_S)
            # The catch-all: whatever a crash interrupted, no final job keeps
            # more than its result and vector.
            s.scrub_finished(KIND)
            while (job := s.claim_next(KIND)) is not None:
                print(f"[upload_jobs] {job.id} started (attempt {job.attempts})", flush=True)
                execute(s, job)
                print(f"[upload_jobs] {job.id} {s.get(job.id).status}", flush=True)
        # The lock is released before this last look, so a job enqueued after
        # the empty claim above either is seen here or finds the lock free and
        # starts its own consumer. Either way no job is left waiting.
        if not s.has_queued(KIND):
            return 0


def _daemonize() -> None:
    """Fork so the consumer is nobody's child: init reaps it, Gunicorn never waits on it."""
    if os.fork() > 0:
        os._exit(0)


def main(argv: list[str]) -> int:
    if argv[:1] == ["consume"]:
        # Everything a job writes is the submitter's: vectors, logs, results.
        # Set here rather than in consume(), which tests call in-process.
        os.umask(0o077)
        _daemonize()
        return consume()
    print("usage: python -m bridge_rna.upload_jobs consume", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
