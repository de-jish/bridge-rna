# Upload jobs: a durable, linkable upload search

Status: built on `feature/upload-jobs`, 2026-12-17.
This is the design, the decisions behind it, and what was actually built.
Where the build departed from the first plan, the plan is recorded as history with the reason it changed.

## The problem

An uploaded counts file is the one query the corpus never embedded, so its 512-d vector has to be computed on the spot.
Measured on this Mac against `examples/osdr_upload_example.csv` at k=100: 21.4 s end to end before this change.
The embed subprocess is about 13 s of that: 3.9 s importing torch, 0.5 s reading counts and mapping orthologs, 0.4 s loading the checkpoint, 8.4 s for the single encode pass.
The rest is the retrieval half: importing it, the memmap scan, and the offline annotation.
The NASA server's CPU is slower, and optional GEO and PubMed enrichment adds network round trips on top.

Before this change the whole thing ran inside one Dash callback, which had two consequences.

1. **The only sign of life was one grey sentence** under the button ("Embedding the uploaded sample and retrieving neighbors..."), with no stage, no elapsed time, and nothing in the Matches panel.
2. **Closing or reloading the tab threw the work away.** The result existed only as the response to that one request, and it held one of the server's eight request threads for the whole embed.

A third reason was given in the first draft of this document and is wrong: that Gunicorn's `--timeout 120` would kill a request running past two minutes.
Production runs `--workers 2 --threads 4`, which selects the `gthread` worker, and for that worker the timeout is a heartbeat on the worker process, not a limit on one request (Gunicorn's own settings documentation says so).
Codex caught this in the design review.
The job design does not depend on it: durability across a closed tab and a free request thread are reason enough.

## What was asked for, and what was built instead of Celery

Joshua's sketch: a database and an asynchronous task manager (Celery), a unique ID per job, a URL that survives closing the page, and polling for progress.
Every property of that sketch is kept.
The task manager is not Celery, for reasons specific to where this runs.

**Celery needs a broker and a second supervised process, and neither exists on the NASA server.**
Celery needs Redis or RabbitMQ, installed and running, plus `celery worker` started beside Gunicorn and kept alive.
Only Joshua can install anything there, Gunicorn is started by hand with an unchanged command line, and `deploy/apply.py` knows how to stop exactly one Gunicorn master and its direct workers.
A Celery worker would be a second long-lived process that nothing starts, nothing stops on a deploy, and nothing upgrades, for a workload of a few uploads a day.

| option | why not |
| --- | --- |
| Celery + Redis | broker install, a second long-lived process to supervise, new dependencies, deploy tooling unaware of it |
| RQ, Dramatiq | the same broker problem (Redis) |
| Huey with its SQLite backend | no broker, but still a consumer to supervise, and a dependency |
| Dash background callbacks (`DiskcacheManager`) | `diskcache`, `multiprocess` and `psutil` as new dependencies; the job belongs to a callback invocation, not to a URL that can be reopened later or on another machine |
| a thread inside the Gunicorn worker | dies with the worker, and the other worker cannot see it: a poll may land on either of two processes |

**What was built: a SQLite job table and one on-demand consumer process.**
Everything is standard library (`sqlite3`, `subprocess`, `fcntl`, `os.fork`), so nothing is installed, nothing new is supervised, and Gunicorn's start command does not change.

### The first plan, and why it changed

The first plan spawned one detached runner per job, each holding a lock on its own job, with a concurrency cap and a slot claimed in SQLite.
Codex's independent assessment, before any of it was built, found four ways that plan fails and proposed the design that shipped:

- **Startup race and double recovery.** Between committing a row and the new runner taking its lock, a poll sees a "dead" runner; two pollers on two workers can then both recover the same job.
- **Permanent queue blockage.** If the runner holding the only slot dies and nobody polls that particular job, every later job waits forever.
- **Mixed releases.** `apply.py` stops Gunicorn, not detached runners, so a runner could import new preprocessing code halfway through an old job.
- **Unbounded processes.** One waiting process per queued job is a task manager implemented badly.

One consumer behind one global lock removes the first two by construction: only the lock holder ever repairs anything, and it repairs the whole queue.
A deploy barrier on the same lock removes the third.

## Architecture

```
browser                     Gunicorn worker (either one)          consumer (at most one, on demand)
-------                     ----------------------------          ---------------------------------
Embed & search  -------->   submit: copy file into the job's
                            directory, insert row, ensure a
                            consumer is alive        --------->   python -m bridge_rna.upload_jobs consume
URL -> /?job=<id>                                                 holds consumer.lock while it works
                                                                  reclaims orphans, sweeps old jobs
every 1.5 s     -------->   poll: read one row; start a           claims the oldest queued job
                            consumer if a job waits with none <-- embed_upload.py --progress (stages)
                                                                  rank, enrich, write result.json
on success      <--------   read result.json once; the browser    deletes the counts; next job
                            decides whether to show it            exits when the queue is empty
```

### The store: `bridge_rna/jobs.py`

A small, generic, durable job table that knows nothing about uploads.

- **Location**: `BRIDGE_RNA_JOBS_DIR`, default `<repo>/.runtime/jobs`.
  `.runtime/` is where `wsgi.py` already puts its temp directory on the server; it is outside every shipped path, `apply.py` never deletes it, and it is git-ignored.
- **One database file**, `jobs.sqlite3`, in WAL mode with a busy timeout, every write in a short `BEGIN IMMEDIATE` transaction, and no filesystem work inside a transaction.
- **One directory per job**, `<id>/`. The root and each job directory are 0700 and every file 0600 (the consumer runs under `umask 077`): they hold a researcher's unpublished counts.
- **The id is a read capability.** `secrets.token_urlsafe(16)`: 128 random bits, 22 characters. The app has no accounts, so a link is a capability, like an unlisted document link. Every id is checked against `^[A-Za-z0-9_-]{22}$` before it touches the filesystem or a query.
- **Cancel is a separate capability.** Each job has a second random secret that only the submitting tab holds, in session storage, compared in constant time. Someone sent the link can watch and open the result but cannot cancel it.
- **States**: `queued -> running -> succeeded | failed | cancelled`. A job also records each stage with the time it began, its attempts, an error sentence and its detail, and `cancel_requested`. A final state is never overwritten (`finish` only updates an active row), so a late write from a superseded attempt cannot undo a cancellation.

### The consumer: one process, started on demand

`bridge_rna/upload_jobs.py consume` takes an exclusive `flock` on `consumer.lock`, and that lock is the whole liveness protocol.
The kernel releases it when the process dies for any reason, SIGKILL and the OOM killer included, which no heartbeat can match.
So "is a consumer alive?" is a non-blocking lock attempt, and anyone may ask it.

- **Who starts it.** A submission, and any poll of a job that is waiting with no consumer alive. Starting one when one is already running is harmless: the newcomer fails to take the lock within two seconds and exits.
- **How it detaches.** The launcher starts `python -m bridge_rna.upload_jobs consume` in its own session with every descriptor closed, and the consumer double-forks, so it is reparented to init and the Gunicorn worker that launched it reaps the short-lived launcher immediately and holds no zombie. Its output goes to `consumer.log`, rotated past 5 MB.
- **What it does.** Under the lock: reclaim orphans, sweep expired jobs, then claim the oldest queued job, run it, and repeat. A job left `running` by a dead consumer goes back to the queue in its original place; a second loss fails it with a sentence saying the server stopped twice while it ran.
- **When it exits.** When the queue is empty. It checks the queue once more after releasing the lock, so a job submitted in the instant between "queue empty" and "lock released" cannot be stranded: either the submitter saw the lock held and the consumer sees the job, or the submitter saw it free and starts a new consumer.
- **One job at a time.** An encode is CPU-bound and loads a 547 MB checkpoint, so running several at once on this server would slow every one of them. Jobs run in submission order and the card says how many are ahead.

### Progress is real stages, never a percentage

The encode is one forward pass with no internal progress to report, and a percentage that is really a timer would break this app's rule that every number says what it is.
So the card shows the stages that actually ran, each with its own measured duration, and the running clock of the current one.

| stage | reported by | measured on this Mac |
| --- | --- | --- |
| Reading counts and mapping genes | `embed_upload.py --progress` | 1.4-1.9 s, most of it importing torch |
| Loading the model | `embed_upload.py --progress` | 0.3-0.5 s |
| Embedding the sample | `embed_upload.py --progress` | 8-12 s |
| Reusing this file's embedding | consumer, instead of the three above | under 0.1 s |
| Ranking the reference samples | consumer | 1-3 s |
| Fetching GEO and PubMed records | consumer, only when enrichment is on | network |
| Saving the result | consumer | under 0.1 s |

A whole fresh upload search took 16-18 s in the browser.
`embed_upload.py --progress` prints one JSON line per stage on stdout; without the flag its output is unchanged.
The consumer sends the subprocess's output to files and reads them every quarter second, rather than through pipes, so a chatty or silent child can never block cancellation.
"Usually about N s" appears only once three uploads have succeeded on that server, as their median, never as a constant written here.

### The vector is kept, so a re-run is fast

Only the embed is slow.
The consumer saves the 512-d vector beside the result, keyed by the SHA-256 of the input bytes, the sample column, and a fingerprint of the embedder.
The fingerprint hashes the *contents* of everything that can change a vector: `embed_upload.py` and every repository module it imports (a test walks its imports and fails if one is missing from the list), the four Bridge RNA model sources, the checkpoint, the ortholog map, the canonical gene list and the exon lengths.
The first draft used the checkpoint's size and modification time; Codex pointed out that size and mtime can survive a changed file, and that preprocessing code was missing entirely.
Hashing the 547 MB checkpoint costs about a second, once: hashes are cached by path, size, mtime and inode.
A reused vector is checked for shape (512,), finiteness and a nonzero norm before it is ranked, and the gene-digest gate (invariant 1) ran when it was first produced.
Searching the same file and column again with a different k or Matching therefore skips straight to ranking.
It is still a job, with its own link and card.

### The result is the exact hits-store payload

`upload_jobs.build_upload_payload` is the construction `run_uploaded_search` did inline, so the map, the table, the CSV and the AI summary read an uploaded result exactly as before; `tests/test_upload_jobs.py` holds it against the old construction, through a `result.json` round trip.
Two fields differ on purpose:

- `job_id`, so the page knows which job a stored result came from;
- `entrez_email` is the generic address, not the submitter's, because anyone holding the link reads this file. The submitter's address is used for the enrichment request and is never written into the result.

The Dash-free helpers this needed moved from `callbacks.py` to `bridge_rna/payloads.py`, so the consumer never imports Dash.
The file is written to a temporary name, fsynced and renamed, before the row says `succeeded`.

### URL and polling

- **The link is `/?job=<id>`**, not a new route, so `navigation_for` and the router's rule against repainting a route already on screen are untouched, and `?q=` from the map keeps working beside it.
- **The shell owns the poll**, beside `hits-store`: `job-store` (session storage: the job this tab follows and its cancel secret), `job-history` (local storage: the last five jobs from this browser), `job-result-store` (memory: one payload for one hand-off) and a 1.5 s `dcc.Interval`. The router destroys a view when you leave it, so a poll inside the retrieval view would stop on a trip to the map.
- **The URL is read from `url.search`, not in `serve_layout`.** Codex noted that `serve_layout` runs for the separate `/_dash-layout` request and cannot reliably see the browser's query string. A link wins over the session: opening one adopts that job.
- **An unchanged job does not redraw.** The poll compares each snapshot without its clocks; the browser advances the clocks itself (`assets/upload-jobs.js`), so the card ticks every second while the server is asked only whether anything changed. Polling stops when the job ends.
- **Nothing per-interaction takes `hits-store`.** The poll reads one SQLite row; `result.json` is read once, when the job first succeeds.

### A newer search always wins

A job can finish long after its tab moved on, and Dash does not order the responses of callbacks that share an output.
So the server never writes a finished job into `hits-store`.
It hands the payload to a clientside gate, which compares `hits-store`'s `modified_timestamp` at that instant with the one recorded when the job was submitted.
If the reader ran a sample or cohort search since, the table keeps it and the card says "You ran another search while this one was running" with **Show these results**.
A job opened from its link always shows, because opening the link is asking for it.
When an upload's result is shown, its summary goes to the same status line under the card that every other search uses, so that line always names the retrieval path of the table on screen.

### Retention and privacy

- The uploaded counts and the subprocess logs are deleted as soon as a job reaches a final state. Only the vector and the result remain.
- Finished jobs older than `BRIDGE_RNA_JOB_RETENTION_DAYS` (default 7) are deleted, row and directory, by a sweep that runs on each submission and each consumer start; directories with no row (an interrupted submission) are swept by the same age rule. A job still queued or running is never swept.
- Submission refuses, with a sentence, when 20 jobs are already waiting or running, or when the jobs directory has under 2 GB free. A full disk during a job fails it with "The server ran out of disk space", not a traceback.
- The staged path in `upload-store` comes from the browser, so it is accepted only if it names a file directly inside this process's staging directory; before, a crafted store could have named any file on the server.
- `deploy/ship.py` can neither ship nor download anything under `.runtime/`, and a test pins that.
- An expired or mistyped link says so in a sentence rather than showing an empty result.

### Cancellation

Cancel by a queued job's owner closes it at once.
For a running job it sets `cancel_requested`; the consumer checks it between stages and every quarter second while the embed subprocess runs, terminates that subprocess (SIGKILL after ten seconds), records `cancelled`, and deletes the counts.
On Linux the subprocess also gets `PR_SET_PDEATHSIG`, so an embed can never outlive a killed consumer.
Enrichment makes one NCBI round trip per hit (minutes at k=1,000) and has no stop hook of its own, so it runs on a thread beside the consumer, which keeps checking for a cancel; a cancelled stage's thread is abandoned and its result discarded.

## The interface

Design read (taste): an Operate-mode progress state inside an HDS scientific instrument; preserve the chrome, low motion, medium density.
Applied as a scoped refinement of the existing stylesheet: HDS tokens only, the existing spinner and button styles, no new fonts or colors.

- **A job card in the rail**, under the action buttons, on every mode tab, because a job opened from its link may land on any of them. It names the file and column, lists each stage (a green check and a duration when done, the spinner and a running clock when current, a hollow ring when still to come), shows the total elapsed time or the queue position, and the link with **Copy link** beside **Cancel search**.
- **A strip in the Matches panel**, where the results will land: the current stage, a running clock, and a thin sliding segment on its top edge that claims activity, not progress. Under reduced motion the segment is a still line and the spinner stops.
- **Endings.** Finished: the card shortens to the file, "Took 18 s" with the stages behind a disclosure, the link and the date it is kept until, and Dismiss. Failed: the error sentence with Show details, as every other path does. Cancelled: one line saying nothing was saved. The table is left as it was on any failure: a failed upload is not a result.
- **Recent upload searches** in the Upload panel, from this browser's local storage, with each job's state and date, so a closed tab with a lost link is one click away. Jobs that were swept drop out of the list.
- **Copy link** works on plain http too: an internal server is not a secure context, so it falls back to selecting the link and copying it the older way.
- Accessibility: a persistent, visually hidden status region beside the card carries only the state's title (queued, running, finished, failed, cancelled), so a screen reader hears each change once; the card is redrawn whole, so a live region inside it would be a new node each time, and the ticking clocks are never announced.

Checked in the running app at 1440 x 900 and at 375 x 812.

## Deployment

- `bridge_rna/jobs.py`, `upload_jobs.py`, `upload_job_view.py`, `payloads.py` and `assets/upload-jobs.js` are in `deploy/runtime-files.json`; `test_deployment` holds shipped against loaded.
- No new package, no new long-lived process, no change to the Gunicorn command.
- **The drain barrier.** `apply.py` takes the consumer's own lock before it stops anything, creating `.runtime/jobs` if no job has ever run (otherwise a search submitted during the apply could start a consumer mid-swap). It waits up to 15 minutes for a running job and holds the lock through the swap, so no job ever runs on half-replaced code and no new consumer can start. If the job is still running at 15 minutes, the apply stops with production unchanged. Jobs submitted meanwhile wait in the queue and are run by the new release, started by the first poll after Gunicorn is back.
- `.runtime/` is in `.gitignore`.

## Tests

- `tests/test_jobs.py` (13): the store. Id validation, permissions, FIFO and queue position, stages, final states that cannot be overwritten, the cancel secret, queued against running cancellation, 30 jobs claimed by 6 threads exactly once, the lock across processes with a SIGKILLed holder, orphan requeue then failure, retention including stray directories.
- `tests/test_upload_jobs.py` (19): the pipeline with a fake embedder, so it runs without torch. Submission and its refusals, stages, payload equality with the old construction, no email in a shared result, vector reuse and its fingerprint, embed failures as sentences, cancellation of a real child process, a wrong-shape vector refused, the whole queue in order, a second consumer leaving, polls starting a consumer.
- `tests/test_upload_job_view.py` (8): every card state, the strip, the recent list, the URL helpers, and the poll's adoption of a link.
- `tests/test_app.py`: Embed & search queues a job and puts its link in the URL; a path the app did not stage is refused; every job-card button is wired.
- `tests/test_deployment.py`: apply waits for a running job before stopping anything, gives up after the deadline with production unchanged, takes the lock even before any job has run, and job files can never be shipped or read back.
- `tests/e2e_upload_check.py`, extended with a job section: the stages that ran with their times, the Matches strip, the link reopening an identical result in a fresh browser with no Cancel offered, a page closed mid-search whose job still finishes, a reloaded tab picking its own job back up, cancel stopping the embed and keeping the table, a newer catalog search winning over a finishing upload and Show these results bringing it in, an unknown link, **two server processes sharing one job table** (submitted on one, followed on the other, identical results), and nothing left on disk but private results and vectors.
