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

- **Location**: `<repo>/.runtime/jobs`.
  `.runtime/` is where `wsgi.py` already puts its temp directory on the server; it is outside every shipped path, `apply.py` never deletes it, and it is git-ignored.
  `BRIDGE_RNA_JOBS_DIR` overrides it for tests and development only: a shipped release (one with `ship.json`) ignores the override, because `apply.py` drains the consumer lock at this one path and its shell need not share Gunicorn's environment.
- **One database file**, `jobs.sqlite3`, in WAL mode with a busy timeout, every write in a short `BEGIN IMMEDIATE` transaction, and no filesystem work inside a transaction. WAL is set once, at first use, under a file lock: switching a new database to WAL takes an exclusive lock that SQLite can refuse without consulting the busy timeout, which failed one in five runs of the twelve-thread first-use test when every connection asked for it.
- **One directory per job**, `<id>/`. The root and each job directory are 0700 and every file 0600 (the consumer runs under `umask 077`): they hold a researcher's unpublished counts.
- **The id is a read capability.** `secrets.token_urlsafe(16)`: 128 random bits, 22 characters. The app has no accounts, so a link is a capability, like an unlisted document link. Every id is checked against `^[A-Za-z0-9_-]{22}$` before it touches the filesystem or a query.
- **Cancel is a separate capability.** Each job has a second random secret that only the submitting tab holds, in session storage, compared in constant time. Someone sent the link can watch and open the result but cannot cancel it.
- **States**: `queued -> running -> succeeded | failed | cancelled`. A job also records each stage with the time it began, its attempts, an error sentence and its detail, and `cancel_requested`. A final state is never overwritten (`finish` only updates an active row), so a late write from a superseded attempt cannot undo a cancellation. Success is also refused once a cancel was requested, so a cancel the submitter was told was accepted can never end in a shareable result.
- **A final job keeps only what a success keeps.** `scrub` deletes everything in a final job's directory except `result.json` and `vector.npy`, and keeps even those only for a success. It runs on every way a job can end: `finish`, a queued job cancelled at once, a queued job closed at its turn, a job failed by two lost consumers, and, as a catch-all, over every final job each time a consumer starts.
- **Capacity is checked inside the insert.** `enqueue(max_active=20)` counts active jobs in the same `BEGIN IMMEDIATE` transaction that inserts, so two workers cannot both take the last slot.

### The consumer: one process, started on demand

`bridge_rna/upload_jobs.py consume` takes an exclusive `flock` on `consumer.lock`, and that lock is the whole liveness protocol.
The kernel releases it when the process dies for any reason, SIGKILL and the OOM killer included, which no heartbeat can match.
So "is a consumer alive?" is a non-blocking lock attempt, and anyone may ask it.

- **Who starts it.** A submission, and any poll of a job that is waiting with no consumer alive. A submission asks *before* it checks capacity, so a queue that is full because its consumer died gets a consumer instead of refusing every newcomer for good. Starting one when one is already running is harmless: the newcomer fails to take the lock within two seconds and exits.
- **When it cannot start.** A launch failure is logged to Gunicorn's error log and never fails the request that asked; the job is already in the table and its link already in the page. A launch leaves a stamp, and the consumer removes it the moment it reaches the lock, so the stamp outlives only a launch still starting or one that never arrived; while it is younger than 15 s no second launch is made, so a broken consumer is not relaunched by every poll of every tab. The first build left the stamp in place, so a job submitted within 15 s of a consumer that had already finished got no consumer at all.
- **How it detaches.** The launcher starts `python -m bridge_rna.upload_jobs consume` in its own session with every descriptor closed, and the consumer double-forks, so it is reparented to init and the Gunicorn worker that launched it reaps the short-lived launcher immediately and holds no zombie. Its output goes to `consumer.log`, rotated past 5 MB.
- **What it does.** Under the lock: reclaim orphans, sweep expired jobs, scrub every final job, then claim the oldest queued job, run it, and repeat. A job left `running` by a dead consumer goes back to the queue in its original place with its stage history cleared; a second loss fails it with a sentence saying the server stopped twice while it ran.
- **Deciding a stage never imports torch.** The vector-reuse fingerprint hashes every candidate location of each reference file rather than asking preflight which one it would pick, because picking imports the model module and so torch; upload embeds also skip preflight's read of the checkpoint's attention config, which `embed_upload.py` repeats from the checkpoint it loads. A fresh embed does still import torch once in the consumer, through preflight's canonical-gene check, which reads its constant from the upstream `generate_archs4_embeddings.py`; the consumer exits when the queue is empty, so that memory is not held by any long-lived process.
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
| Fetching GEO and PubMed records | consumer, only when enrichment is on | network; 610 s at 1,000 matches, where it hit its 10-minute ceiling |
| Saving the result | consumer | under 0.1 s |

A whole fresh upload search took 16-18 s in the browser.
`embed_upload.py --progress` prints one JSON line per stage on stdout; without the flag its output is unchanged.
The consumer sends the subprocess's output to files and reads them every quarter second, rather than through pipes, so a chatty or silent child can never block cancellation.
"Usually about N s" appears only once three uploads have succeeded on that server, as their median, never as a constant written here.
The median is taken only over searches of the same shape, with GEO enrichment or without, because one enriched search at 1,000 matches took 650 s against 12-40 s for the rest; and until it has finished, the GEO stage carries its ceiling in its label, "(up to 10 min)".
So the longest a single search can run is about twenty minutes: the embed's 10-minute timeout plus the enrichment's 10-minute limit plus a few seconds of ranking; measured worst on this Mac, 1,000 matches with enrichment, was 11 minutes. A queue of up to 20 searches can add to that in front of it.
Once the running clock passes that median the browser rewrites it as "taking longer than the usual N s": the card is redrawn only when a stage changes, and on 2026-12-17 a 22 s embed read "usually about 19 s" at 0:25.

### The vector is kept, so a re-run is fast

Only the embed is slow.
The consumer saves the 512-d vector beside the result, keyed by the SHA-256 of the input bytes, the sample column, and a fingerprint of the embedder.
The fingerprint hashes the *contents* of everything that can change a vector: `embed_upload.py` and every repository module it imports (a test walks its imports and fails if one is missing from the list), the four Bridge RNA model sources, the checkpoint, the ortholog map, the canonical gene list and the exon lengths.
The first draft used the checkpoint's size and modification time; Codex pointed out that size and mtime can survive a changed file, and that preprocessing code was missing entirely.
Hashing the 547 MB checkpoint costs about a second, once: hashes are cached by path, size, mtime and inode.
A reused vector is checked for shape (512,), finiteness and a nonzero norm before it is ranked, and the gene-digest gate (invariant 1) ran when it was first produced.
Searching the same file and column again with a different k or Matching therefore skips straight to ranking, and the status line says the embedding was saved by an earlier search rather than computed live.
It is still a job, with its own link and card.

**A vector is reused only from jobs this tab submitted, proved by each job's cancel secret** (`JobStore.owned`).
Reusing a stranger's vector would be scientifically identical, but the stage list, and the timing, would tell anyone holding the same file that someone on this server had already searched it.
The first fix sent the ids from the recent list, and an id is only a read capability: anyone sent a job's link could have claimed it and learned whether a file of theirs was the one searched.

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
- **Nothing per-interaction takes `hits-store`.** The poll reads one SQLite row and hits-store's timestamp; `result.json` is read when a succeeded job's result has to be offered to the page.
- **The tab keeps the cancel secret of every job it submitted this session**, up to the queue's own cap of 20, not just the one it follows, so following a newer job never takes away the power to cancel an older one reopened from the recent list.

### A newer search always wins

A job can finish long after its tab moved on, and Dash does not order the responses of callbacks that share an output.
So the server never writes a finished job into `hits-store`.
It offers the payload to a clientside gate (`assets/upload-jobs.js`), which decides in the browser, at that instant:

1. If `hits-store` already holds this job's result (its `job_id`), nothing is written.
2. If `hits-store`'s `modified_timestamp` is the one recorded when the job was submitted, or when its link was opened in this tab, nothing has been searched since: the result is shown.
3. Otherwise a newer search is on screen. The table keeps it, and the card says "A later search is in the table, so these results are not shown" with **Show these results**.

Three details make that hold, each found in review.

- **A link counts from when it was opened, not for ever.** The first build let a job adopted from a link bypass the timestamp, so a search run after opening the link was overwritten when the job finished.
- **Whether the result is on screen is asked afresh on every page load**, never trusted from a flag in session storage. The first build stored "offered" before the browser had the payload, so a reload in between lost the result, and reopening a link after another search showed the job's card beside the other search's matches.
- **Every search payload carries `searched_at`.** `dcc.Store` moves `modified_timestamp` only when its data changes by deep equality (checked in Dash 4.4's bundle), so rerunning the identical search after submitting an upload left the timestamp still, and the finishing upload replaced it.

When an upload's result is shown, its summary goes to the same status line under the card that every other search uses, so that line always names the retrieval path of the table on screen.

### Retention and privacy

- The uploaded counts and the subprocess logs are deleted as soon as a job reaches a final state, however it ended. Only a success keeps anything: its vector and its result.
- A finished job past `BRIDGE_RNA_JOB_RETENTION_DAYS` (default 7) is gone the moment it is past, whether or not a sweep has run: its snapshot reads as missing and its result cannot be loaded, and the poll that notices sweeps it. The sweep also runs on each submission and each consumer start; directories with no row (an interrupted submission) are swept by the same age rule. A job still queued or running is never swept.
- A result that vanishes between the poll's snapshot and its read (swept, or damaged) shows as expired, not as a success with nothing to show.
- The recent list drops jobs that are gone or past their retention, from local storage as well as from the screen, so a filename and a link do not outlive the result they point to. The list itself stays: a `?job=` link is in that browser's own history anyway, so hiding it would protect nothing on a shared profile.
- Submission refuses, with a sentence, when 20 jobs are already waiting or running, or when the jobs directory has under 2 GB free. A full disk during a job fails it with "The server ran out of disk space", not a traceback.
- The staged path in `upload-store` comes from the browser, so it is accepted only if it names a regular `upload_*` file, not a symlink, directly inside an app staging directory under the shared temp root; before, a crafted store could have named any file on the server. "An" app staging directory and not "this process's": Gunicorn runs two workers, and the upload and the Embed & search that uses it can land on different ones, which the first build of this check refused.
- A staged upload no page can reach any more (its tab reloaded, so `upload-store` is gone) is deleted after six hours unused, instead of living until the server process exits. A search refreshes its clock. The reaper's look-then-delete and a search's look-then-refresh share one lock across workers, so a file is never deleted on an age read just before a search restarted it.
- `deploy/ship.py` can neither ship nor download anything under `.runtime/`, and a test pins that.
- An expired or mistyped link says so in a sentence rather than showing an empty result.

### Cancellation

Cancel by a queued job's owner closes it at once.
For a running job it sets `cancel_requested`; the consumer checks it between stages and every quarter second while the embed subprocess runs, terminates that subprocess (SIGKILL after ten seconds), records `cancelled`, and deletes the counts.
On Linux the subprocess also gets `PR_SET_PDEATHSIG`, so an embed can never outlive a killed consumer.
Enrichment makes several NCBI round trips per match, minutes at k=1,000, so its HTTP session checks for a cancel before every request and sends nothing once one is asked for; it also runs on a thread beside the consumer so the job ends promptly even while one request is in flight.
It also stops after 10 minutes, keeps what it fetched, and says so in the summary, so a slow NCBI cannot hold the only consumer for hours.
A cancel that arrives while the result is being written still wins: success is refused, and the file just written is deleted.

## The interface

Design read (taste): an Operate-mode progress state inside an HDS scientific instrument; preserve the chrome, low motion, medium density.
Applied as a scoped refinement of the existing stylesheet: HDS tokens only, the existing spinner and button styles, no new fonts or colors.

- **A job card in the rail**, under the action buttons, on every mode tab, because a job opened from its link may land on any of them. It names the file and column, lists each stage (a green check and a duration when done, the spinner and a running clock when current, a hollow ring when still to come), shows the total elapsed time or the queue position, and the link with **Copy link** beside **Cancel search**.
- **A strip in the Matches panel**, where the results will land: the current stage, a running clock, and a thin sliding segment on its top edge that claims activity, not progress. Under reduced motion the segment is a still line and the spinner stops.
- **Endings.** Finished: the card shortens to the file, "Took 18 s" with the stages behind a disclosure, the link and the date it is kept until, and Dismiss. Failed: the error sentence with Show details, as every other path does. Cancelled: one line saying nothing was saved. The table is left as it was on any failure: a failed upload is not a result.
- **Recent upload searches** in the Upload panel, from this browser's local storage, so a closed tab with a lost link is one click away. Each row is the file and column on one line and, below it, the number of matches, "plain cosine" when that was the scoring, the state, and the time to the minute: with the day alone, two searches of one column on one day were indistinguishable. Jobs that were swept drop out of the list.
- **An empty column is refused, not searched.** The blank template (`examples/upload_template.csv`) used to be embedded and come back with five meaningless matches. `util.counts_column_reason` refuses a column with no counts, negative or infinite values as the file is loaded when the preview is the whole file, and the embed script repeats the check over the whole column and also refuses counts that fall only on genes outside the model's 15,165.
- **Copy link** works on plain http too: an internal server is not a secure context, so it falls back to selecting the link and copying it the older way.
- Accessibility: a persistent, visually hidden status region beside the card carries only the state's title (queued, running, finished, failed, cancelled), so a screen reader hears each change once; the card is redrawn whole, so a live region inside it would be a new node each time, and the ticking clocks are never announced.

Checked in the running app at 1440 x 900 and at 375 x 812.

## Deployment

- `bridge_rna/jobs.py`, `upload_jobs.py`, `upload_job_view.py`, `payloads.py` and `assets/upload-jobs.js` are in `deploy/runtime-files.json`; `test_deployment` holds shipped against loaded.
- No new package, no new long-lived process, no change to the Gunicorn command.
- **The drain barrier.** `apply.py`, and `apply.py recover`, take the consumer's own lock before they stop or replace anything, creating `.runtime/jobs` if no job has ever run (otherwise a search submitted during the apply could start a consumer mid-swap). It waits up to 15 minutes for a running job and holds the lock through the swap, so no job ever runs on half-replaced code and no new consumer can start. If the job is still running at 15 minutes, the apply stops with production unchanged. Jobs submitted meanwhile wait in the queue and are run by the new release, started by the first poll after Gunicorn is back.
- `.runtime/` is in `.gitignore`.

## Tests

- `tests/test_jobs.py` (19): the store. Id validation, permissions, FIFO and queue position, stages, final states that cannot be overwritten, success refused after a cancel, the cancel secret, queued against running cancellation, 30 jobs claimed by 6 threads exactly once, the lock across processes with a SIGKILLed holder, orphan requeue then failure with nothing kept, a retry's fresh stage history, scrubbing, concurrent first use, retention including stray directories.
- `tests/test_upload_jobs.py` (32): the pipeline with a fake embedder, so it runs without torch. Submission and its refusals, capacity under 8 concurrent submissions, a full queue with a dead consumer, stages, payload equality with the old construction, no email in a shared result, vector reuse scoped to the browser and named in the status line, embed failures as sentences, cancellation of a real child process and in every later stage, a cancel after the last check, enrichment's time limit, expiry without a sweep, the whole queue in order, a second consumer leaving. The real launcher (a launch failure never fails the request and is not retried at once) and the real fingerprint (in a subprocess: torch is never imported).
- `tests/test_upload_job_view.py` (17): every card state, the strip, the recent list and its pruning, the URL helpers, the poll's adoption of a link with this tab's secret, a page load reopening the hand-off, a result gone between poll and read, and the gate itself run in Node against the served `assets/upload-jobs.js` for each ordering the review constructed.
- `tests/test_app.py`: Embed & search queues a job and puts its link in the URL; a path the app did not stage is refused; every job-card button is wired.
- `tests/test_deployment.py`: apply waits for a running job before stopping anything, gives up after the deadline with production unchanged, takes the lock even before any job has run; recover waits too; a shipped release keeps jobs where apply drains them; and job files can never be shipped or read back.
- `tests/test_app.py`: a file staged by one worker is searched by the other, and a symlink or `..` path into a staging directory is refused.
- `tests/e2e_upload_check.py`, extended with a job section: the stages that ran with their times, the Matches strip, the link reopening an identical result in a fresh browser with no Cancel offered, a page closed mid-search whose job still finishes, a reloaded tab picking its own job back up, cancel stopping the embed and keeping the table, an identical catalog search rerun after submitting still winning over the finishing upload, a reload that keeps offering it, and Show these results bringing it in, an unknown link, **two server processes sharing one job table** (submitted on one, followed on the other, identical results), and nothing left on disk but private results and vectors.

## Review

Codex reviewed the design before it was built (it replaced the per-job runner with the single consumer; see "The first plan") and the built branch at `95bd7f5`.
The second review reported 22 findings.
Each was checked against the code, and most reproduced with a failing test before the fix.

| # | finding | outcome |
| --- | --- | --- |
| 1 | a file staged by one Gunicorn worker refused by the other | fixed; about half of production submissions would have failed |
| 2 | a result readable after its seven days if nobody submitted | fixed: expiry is checked on read |
| 3 | cancelled and twice-lost jobs kept the counts and vector | fixed: one scrub on every ending |
| 4 | a job opened from its link overwrote a later search | fixed: a link counts from when it was opened |
| 5 | an identical rerun did not move hits-store's timestamp | confirmed in Dash's bundle; fixed with `searched_at` |
| 6 | a cancel during saving could still end in success | fixed: success refused after a cancel |
| 7 | reuse revealed that someone else had searched a file | fixed: reuse needs the job's cancel secret |
| 8 | a full queue with a dead consumer stayed stuck | fixed: a consumer is ensured before refusing |
| 9 | reopening a link after another search mixed the two | fixed: the hand-off is asked afresh on load |
| 10 | a reload between offer and gate lost the result | fixed by the same change |
| 11 | a result swept between poll and read showed as success | fixed: shows as expired |
| 12 | a cancel during enrichment waited for every request | fixed: checked before every request, plus a 10-minute limit |
| 13 | apply could lock a different jobs directory | fixed: a shipped release has one jobs directory |
| 14 | recover replaced code without the drain barrier | fixed |
| 15 | a launch failure after the insert lost the link | fixed: never raised, logged, rate-limited |
| 16 | the capacity check raced | fixed: inside the insert's transaction |
| 17 | the recent list on a shared browser profile | partly accepted: gone and expired entries are pruned from storage, including one that expires while on the card; the list stays, because the same links are in that browser's history anyway |
| 18 | following a newer job lost the older one's cancel secret | fixed: the tab keeps the secrets of up to 20 jobs, the queue's cap |
| 19 | concurrent first use could fail on a WAL sidecar | fixed |
| 20 | the consumer imported torch to fingerprint | fixed; a subprocess test pins it |
| 21 | a retried job showed its lost attempt's stages as done | fixed |
| 22 | a reused embedding was described as embedded live | fixed |

Two defects were found by the new tests themselves while fixing these: the enrichment call passed a keyword that collided with the cancel wrapper's own parameter, which would have failed every enriched upload; and the browser suite's staging check counted every app's staged files on the machine rather than its own server's.

Codex re-reviewed the fixes and judged 17 fixed and five partly fixed; it also found new defects.
Each was checked against the code and, except where rejected below, reproduced by a test that failed first.

- **A consumer that finished quickly held back the next launch.** Fixed as described under "When it cannot start"; `test_a_consumer_that_finished_quickly_never_holds_back_the_next_launch`.
- **A cancelled enrichment could still send the current match's remaining requests.** Fixed: the session refuses every request after a stop; `test_a_stop_sends_no_further_ncbi_request` drives the real loop against a fake NCBI.
- **The reaper could delete a file a search was refreshing.** Fixed with the shared staging lock.
- **The changed-embedder test no longer tested the fingerprint**, because it allowed no reuse in the first place. It now allows it, so only the fingerprint can refuse.
- **Reuse trusted ids from the browser** (7), **ten secrets for twenty active jobs** (18), and **an expired job left in the recent list** (17): fixed as above.
- **The browser suite's consumer check used the machine's process table**, so another app's consumer failed it; it now asks this suite's own lock. Its reload check now waits for the table, which is drawn by a different callback from the card.
- **Rejected: reopening the same link after another search should show the job (9).** A reload of `/?job=A` and a deliberate reopening of it are the same request, and the first must never overwrite a newer search, so both offer **Show these results**; opening a link from any other address adopts it and shows it. One click is the cost of never losing a search.
- **Not applicable: an older consumer with a custom jobs directory during the first upgrade.** No release with upload jobs has been deployed, so no such consumer exists.

