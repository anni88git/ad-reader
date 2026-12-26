"""Persistent, recoverable processing jobs.

* enqueue() copies the uploaded image into data/jobs/<id>/ before anything else happens, so a
  browser refresh, an API failure or a crash never loses the ad.
* Each stage writes a checkpoint (ocr.pkl, raw.json, verifier.json, record.json). A retry resumes
  at the first missing checkpoint - a model call that already succeeded is never paid for twice.
* Statuses: queued -> processing -> completed | retrying (automatic, bounded, with backoff) | failed.
  Failed jobs are never deleted; retry() puts them back in the queue.
* The extraction / validation / linking code is the unchanged pipeline code.
"""
from __future__ import annotations

import hashlib
import json
import logging
import pickle
import random
import shutil
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import ocr as ocr_mod
from . import opsdb, usage
from . import preprocess as pp
from .config import DATA_DIR, verification_disabled
from .extract import extract
from .fallback_extract import DEGRADED_FLAG, apply_degraded_review_caps, extract_from_ocr
from .db_link import safe_link_records
from .schema import RawExtraction
from .segment import AdRegion
from .validate import validate
from .verify import verify
from .vlm import DEFERRAL_WINDOW_S, ProviderError, VLMClient

logger = logging.getLogger(__name__)

JOBS_DIR = DATA_DIR / "jobs"
BACKOFF_S = [30, 90]                 # wait before automatic retry 1, 2 (then terminal failed on attempt 3)
MAX_ATTEMPTS = 3
STALE_S = 180                        # processing job without heartbeat for this long -> recovered
MAX_LAST_ERROR_CHARS = 2500
ACTIVE = ("queued", "processing", "retrying")


class JobCancelled(RuntimeError):
    """Raised internally when a job is cancelled while a worker is executing it."""


# ------------------------------------------------------------------------------------ queue API
def _dedupe_key(data: bytes, options: dict) -> str:
    return hashlib.sha256(data + json.dumps(options, sort_keys=True).encode()).hexdigest()[:32]


def enqueue(data: bytes, name: str, options: dict | None = None, conn=None) -> int:
    """Store the image and create a job. The same image + options returns the existing job
    (so a refresh or a double click does not create duplicates)."""
    c = conn or opsdb.connect()
    options = options or {}
    key = _dedupe_key(data, options)
    row = c.execute("SELECT id FROM jobs WHERE dedupe_key = ? ORDER BY id DESC LIMIT 1", (key,)).fetchone()
    if row:
        return row["id"]
    now = time.time()
    suffix = Path(name).suffix.lower() if Path(name).suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") else ".png"
    cur = c.execute("INSERT INTO jobs(status, stage, name, input_path, dedupe_key, options, max_attempts, "
                    "created_at, updated_at) VALUES ('queued', 'queued', ?, '', ?, ?, ?, ?, ?)",
                    (name, key, json.dumps(options), MAX_ATTEMPTS, now, now))
    jid = cur.lastrowid
    d = job_dir(jid)
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"input{suffix}"
    p.write_bytes(data)
    c.execute("UPDATE jobs SET input_path = ? WHERE id = ?", (str(p), jid))
    return jid


def find(data: bytes, options: dict | None = None, conn=None) -> int | None:
    """Existing job for this exact image + options, if any (without creating one)."""
    r = (conn or opsdb.connect()).execute("SELECT id FROM jobs WHERE dedupe_key = ? ORDER BY id DESC LIMIT 1",
                                          (_dedupe_key(data, options or {}),)).fetchone()
    return r["id"] if r else None


def job_dir(jid: int) -> Path:
    return JOBS_DIR / f"{jid:06d}"


def get(jid: int, conn=None) -> dict | None:
    r = (conn or opsdb.connect()).execute("SELECT * FROM jobs WHERE id = ?", (jid,)).fetchone()
    return _row(r) if r else None


def list_jobs(limit: int = 100, conn=None) -> list[dict]:
    return [_row(r) for r in (conn or opsdb.connect()).execute("SELECT * FROM jobs ORDER BY id DESC LIMIT ?", (limit,))]


def _row(r) -> dict:
    d = dict(r)
    d["options"] = json.loads(d.get("options") or "{}")
    return d


def retry(jid: int, conn=None) -> None:
    """Put a failed job back in the queue (manual retry). Checkpoints are kept; stale error and
    attempt timer are cleared while `created_at` preserves total job age."""
    c = conn or opsdb.connect()
    c.execute("UPDATE jobs SET status='queued', attempts=0, next_attempt_at=NULL, error_kind=NULL, "
              "last_error=NULL, attempt_started_at=NULL, heartbeat_at=NULL, updated_at=? "
              "WHERE id=? AND status='failed'", (time.time(), jid))


def rerun(jid: int, conn=None) -> bool:
    """Re-run a completed/degraded/failed job with AI: remove `raw_degraded.json`, `record.json`,
    `verifier.json`, and `defer.json` (keeping `input.*` and `ocr.pkl`) and requeue."""
    d = job_dir(jid)
    for fname in ("raw_degraded.json", "record.json", "verifier.json", "defer.json"):
        p = d / fname
        if p.exists():
            p.unlink(missing_ok=True)
    c = conn or opsdb.connect()
    cur = c.execute(
        "UPDATE jobs SET status='queued', stage='queued', attempts=0, next_attempt_at=NULL, "
        "error_kind=NULL, last_error=NULL, attempt_started_at=NULL, heartbeat_at=NULL, "
        "completed_at=NULL, updated_at=? WHERE id=?",
        (time.time(), jid),
    )
    return cur.rowcount > 0


def _first_deferral_at(d: Path) -> float | None:
    f = d / "defer.json"
    if not f.exists():
        return None
    try:
        return float(json.loads(f.read_text(encoding="utf-8")).get("first_at"))
    except Exception:
        return None


def _record_deferral(d: Path, now: float) -> float:
    existing = _first_deferral_at(d)
    if existing is not None:
        return existing
    d.mkdir(parents=True, exist_ok=True)
    (d / "defer.json").write_text(json.dumps({"first_at": now}), encoding="utf-8")
    return now


def _clear_deferral(d: Path) -> None:
    p = d / "defer.json"
    if p.exists():
        p.unlink(missing_ok=True)


def retry_now(jid: int, conn=None) -> bool:
    """Clear retry backoff so a waiting 'retrying' job is picked up immediately by a worker."""
    c = conn or opsdb.connect()
    cur = c.execute("UPDATE jobs SET next_attempt_at=NULL, updated_at=? "
                    "WHERE id=? AND status='retrying' AND attempts < max_attempts", (time.time(), jid))
    return cur.rowcount > 0


def cancel(jid: int, conn=None) -> bool:
    """Stop waiting for a queued / processing / retrying job (user action): it becomes 'failed' with
    'cancelled by user', so it can be retried. Checkpoints are kept. In-flight worker writes are guarded
    by status='processing', so cancellation is never overwritten back to retrying/completed."""
    c = conn or opsdb.connect()
    cur = c.execute("UPDATE jobs SET status='failed', last_error='cancelled by user', error_kind='cancelled', "
                    "next_attempt_at=NULL, updated_at=? WHERE id=? AND status IN ('queued','processing','retrying')",
                    (time.time(), jid))
    return cur.rowcount > 0


def claim(worker: str, conn=None, job_id: int | None = None) -> dict | None:
    """Atomically take the next due job (or the given job, if it is waiting). Safe with several workers.
    A specific job is taken even if its retry back-off has not elapsed ("retry now")."""
    c = conn or opsdb.connect()
    now = time.time()
    c.execute("BEGIN IMMEDIATE")
    try:
        if job_id is not None:
            r = c.execute("SELECT id FROM jobs WHERE id = ? AND status IN ('queued','retrying')", (job_id,)).fetchone()
        else:
            r = c.execute("SELECT id FROM jobs WHERE status IN ('queued','retrying') AND "
                          "(next_attempt_at IS NULL OR next_attempt_at <= ?) ORDER BY id LIMIT 1", (now,)).fetchone()
        if not r:
            c.execute("COMMIT")
            return None
        c.execute("UPDATE jobs SET status='processing', attempts=attempts+1, worker=?, heartbeat_at=?, "
                  "attempt_started_at=?, next_attempt_at=NULL, updated_at=? WHERE id=?",
                  (worker, now, now, now, r["id"]))
        c.execute("COMMIT")
    except Exception:
        c.execute("ROLLBACK")
        raise
    return get(r["id"], c)


def recover_stale(conn=None, stale_s: float = STALE_S) -> int:
    """Jobs left 'processing' by a crashed worker go back to retrying, or fail permanently once
    attempts >= max_attempts."""
    c = conn or opsdb.connect()
    now = time.time()
    cutoff = now - stale_s
    cur_failed = c.execute(
        "UPDATE jobs SET status='failed', next_attempt_at=NULL, error_kind='stale', "
        "last_error=COALESCE(last_error,'') || ' [worker stopped during processing - max attempts reached]', "
        "updated_at=? WHERE status='processing' AND COALESCE(heartbeat_at, updated_at) < ? "
        "AND attempts >= max_attempts", (now, cutoff))
    cur_retry = c.execute(
        "UPDATE jobs SET status='retrying', next_attempt_at=?, "
        "last_error=COALESCE(last_error,'') || ' [worker stopped during processing - recovered]', "
        "updated_at=? WHERE status='processing' AND COALESCE(heartbeat_at, updated_at) < ? "
        "AND attempts < max_attempts", (now, now, cutoff))
    return cur_failed.rowcount + cur_retry.rowcount


def _set(c, jid: int, **kw) -> bool:
    """Update job row only if still 'processing' (prevents overwriting user cancellation)."""
    kw["updated_at"] = time.time()
    cols = ", ".join(f"{k}=?" for k in kw)
    cur = c.execute(f"UPDATE jobs SET {cols} WHERE id=? AND status='processing'", (*kw.values(), jid))
    return cur.rowcount > 0


def _is_cancelled(c, jid: int) -> bool:
    r = c.execute("SELECT status FROM jobs WHERE id=?", (jid,)).fetchone()
    return r is None or r["status"] != "processing"


# ------------------------------------------------------------------------------------ runner
@dataclass
class JobOutput:
    record: object
    raw: RawExtraction
    ocr: object
    image: np.ndarray
    region: AdRegion | None
    verifier_raw: RawExtraction | None


def _image_for(job: dict) -> tuple[np.ndarray, AdRegion | None]:
    img = pp.load_image(Path(job["input_path"]).read_bytes())
    reg = job["options"].get("region")
    if reg:
        region = AdRegion(job["options"].get("region_label", "ad"), tuple(int(x) for x in reg))
        return region.crop(img), region
    return img, None


class _Heartbeat:
    def __init__(self, jid: int, every: float = 15):
        self.jid, self.every, self._stop = jid, every, threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        c = opsdb.connect()
        try:
            while not self._stop.wait(self.every):
                cur = c.execute("UPDATE jobs SET heartbeat_at=? WHERE id=? AND status='processing'",
                                (time.time(), self.jid))
                if cur.rowcount == 0:
                    break
        finally:
            c.close()

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()


def run_job(job: dict, client_factory=VLMClient, conn=None, final_attempt: bool = False) -> JobOutput:
    """Run (or resume) one job. Raises ProviderError for model-call failures."""
    c = conn or opsdb.connect()
    jid, opt, d = job["id"], job["options"], job_dir(job["id"])
    d.mkdir(parents=True, exist_ok=True)
    img, region = _image_for(job)
    client = None
    readonly = job["status"] == "completed"        # re-opening a finished job: no status writes

    def stage(name):
        if not readonly:
            if not _set(c, jid, stage=name):
                raise JobCancelled(f"job #{jid} cancelled before stage '{name}'")

    def check_active():
        if not readonly and _is_cancelled(c, jid):
            raise JobCancelled(f"job #{jid} cancelled")

    def get_client():
        nonlocal client
        if client is None:
            client = client_factory()
        return client

    token = usage.current_job.set(jid)
    try:
        # 1. OCR (local CPU) - checkpoint
        check_active()
        f_ocr = d / "ocr.pkl"
        if f_ocr.exists():
            ocr = pickle.loads(f_ocr.read_bytes())
        elif opt.get("ocr_cache") and Path(opt["ocr_cache"]).exists():
            ocr = pickle.loads(Path(opt["ocr_cache"]).read_bytes())
            f_ocr.write_bytes(pickle.dumps(ocr))
        else:
            stage("ocr")
            ocr = ocr_mod.run_ocr(img, langs=tuple(opt.get("langs") or ocr_mod.DEFAULT_LANGS))
            f_ocr.write_bytes(pickle.dumps(ocr))
        # 2. extraction (model call) - checkpoint (or degraded OCR-only checkpoint)
        check_active()
        f_raw = d / "raw.json"
        f_deg = d / "raw_degraded.json"
        degraded = False
        if f_raw.exists():
            rj = json.loads(f_raw.read_text(encoding="utf-8"))
        elif f_deg.exists():
            rj = json.loads(f_deg.read_text(encoding="utf-8"))
            degraded = True
        elif opt.get("raw_cache") and Path(opt["raw_cache"]).exists():
            cached = json.loads(Path(opt["raw_cache"]).read_text(encoding="utf-8"))
            rj = {"raw": cached["raw"], "model": cached.get("model", "?") + " (cached)",
                  "seconds": 0, "validated": True}
            f_raw.write_text(json.dumps(rj, ensure_ascii=False), encoding="utf-8")
        else:
            stage("extract")
            try:
                run = extract(img, ocr, client=get_client())
                rj = {"raw": run.raw.model_dump(), "model": run.model, "seconds": run.seconds,
                      "tokens_in": run.tokens_in, "tokens_out": run.tokens_out,
                      "validated": bool(getattr(run, "validated", True)),
                      "provider": getattr(run, "provider", "")}
                f_raw.write_text(json.dumps(rj, ensure_ascii=False), encoding="utf-8")
                _clear_deferral(d)
            except ProviderError as e:
                if readonly:
                    raise
                now = time.time()
                first_def = _first_deferral_at(d)
                defer_age = (now - first_def) if first_def is not None else 0.0
                can_defer = (e.retry_after_s is not None and e.retry_after_s <= DEFERRAL_WINDOW_S
                             and defer_age < DEFERRAL_WINDOW_S)
                if can_defer:
                    _record_deferral(d, now)
                    raise
                # Nothing will reopen within 10 min, or deferral cap reached -> OCR-only fallback
                deg_raw = extract_from_ocr(ocr)
                rj = {"raw": deg_raw.model_dump(), "model": "ocr-fallback", "seconds": 0,
                      "degraded": True, "validated": False, "last_error": str(e)[:MAX_LAST_ERROR_CHARS]}
                f_deg.write_text(json.dumps(rj, ensure_ascii=False), encoding="utf-8")
                _clear_deferral(d)
                degraded = True
        raw = RawExtraction.model_validate(rj["raw"])
        # 3. independent verifier (model call) - checkpoint. Skipped for degraded OCR jobs and
        #    when verification is disabled via env / providers.json.
        check_active()
        f_ver = d / "verifier.json"
        ver, models = None, [rj["model"]]
        want_verifier = (not degraded) and opt.get("verifier", True) and not verification_disabled()
        if f_ver.exists():
            vj = json.loads(f_ver.read_text(encoding="utf-8"))
        elif degraded:
            vj = {"failed": "skipped (OCR-only fallback)"}
        elif want_verifier:
            cl = get_client()
            if not cl.cfg.verifier_model:
                vj = {"failed": "no verifier model configured"}
            else:
                stage("verify")
                try:
                    v = verify(img, cl, model=cl.cfg.verifier_model)
                    vj = {"raw": v.raw.model_dump(), "model": v.model, "seconds": v.seconds}
                except ProviderError as e:
                    if e.transient and not final_attempt:
                        raise
                    vj = {"failed": str(e)[:300]}
                except ValueError as e:                     # unparseable verifier reply
                    vj = {"failed": f"invalid verifier reply: {e}"[:300]}
            f_ver.write_text(json.dumps(vj, ensure_ascii=False), encoding="utf-8")
        else:
            vj = {"failed": "verification disabled"}
        if vj.get("raw"):
            ver = RawExtraction.model_validate(vj["raw"])
            models.append(f"verifier: {vj['model']}")
        else:
            models.append(f"verifier failed: {vj.get('failed')}")
        # 4. deterministic validation + master-data linking (unchanged pipeline code)
        check_active()
        stage("validate")
        from .pipeline import ocr_corpus_key
        rec = validate(raw, ocr, image=img, image_name=job["name"], verifier=ver)
        safe_link_records(rec, ocr_corpus_key(ocr))   # DB failure -> unresolved, never invented IDs
        if degraded or rj.get("degraded"):
            apply_degraded_review_caps(rec)
        elif rj.get("validated") is False:
            flag = f"unvalidated model used: {rj.get('model')} (not yet scored on held-out benchmark)"
            if flag not in rec.record_flags:
                rec.record_flags.insert(0, flag)
        rec.models_used = models
        rec.timings_s = {"extract": rj.get("seconds", 0)}
        check_active()
        (d / "record.json").write_text(rec.model_dump_json(indent=1), encoding="utf-8")
        return JobOutput(rec, raw, ocr, img, region, ver)
    finally:
        usage.current_job.reset(token)


def load_output(jid: int) -> JobOutput | None:
    """Artifacts of a completed job, re-validated with the current rules (as the app cache did)."""
    job = get(jid)
    if not job or job["status"] != "completed":
        return None
    return run_job(job, client_factory=_no_client)


def _no_client():
    raise RuntimeError("completed job is missing a checkpoint")


def process_next(worker: str, client_factory=VLMClient, conn=None, job_id: int | None = None) -> dict | None:
    """Claim one due job (or `job_id`) and run it. Returns the job row after processing, or None
    if nothing was claimable (idle, or the job is already being processed elsewhere)."""
    c = conn or opsdb.connect()
    job = claim(worker, c, job_id)
    if not job:
        return None
    jid = job["id"]
    final = job["attempts"] >= job["max_attempts"]
    try:
        with _Heartbeat(jid):
            out = run_job(job, client_factory, c, final_attempt=final)
        is_degraded = (job_dir(jid) / "raw_degraded.json").exists() and not (job_dir(jid) / "raw.json").exists()
        done_kind = "degraded" if is_degraded else None
        done_err = DEGRADED_FLAG if is_degraded else None
        if not _set(c, jid, status="completed", stage="done", last_error=done_err, error_kind=done_kind,
                    next_attempt_at=None, completed_at=time.time()):
            logger.info("job #%s completed in worker after status changed; preserving DB status", jid)
    except JobCancelled:
        logger.info("job #%s cancelled while processing; skipping status write", jid)
    except ProviderError as e:
        err_msg = f"attempt {job['attempts']}: {e}"[:MAX_LAST_ERROR_CHARS]
        d = job_dir(jid)
        first_def = _first_deferral_at(d)
        defer_age = (time.time() - first_def) if first_def is not None else 0.0
        # Section 5 deferral: provider reopens within 10 min -> wait without consuming an attempt
        if (e.retry_after_s is not None and e.retry_after_s <= DEFERRAL_WINDOW_S
                and defer_age < DEFERRAL_WINDOW_S):
            wait = float(e.retry_after_s) + 5.0 + random.uniform(0.0, 5.0)
            new_attempts = max(0, job["attempts"] - 1)
            if _set(c, jid, status="retrying", attempts=new_attempts,
                    next_attempt_at=time.time() + wait,
                    last_error=err_msg, error_kind="deferred_quota"):
                logger.warning("job #%s deferred %.1fs waiting for quota (%s): %s",
                               jid, wait, e.kind, err_msg)
            else:
                logger.info("job #%s deferred after status changed (cancelled); preserving DB status", jid)
        elif e.transient and not final:
            wait = BACKOFF_S[min(job["attempts"] - 1, len(BACKOFF_S) - 1)]
            if _set(c, jid, status="retrying", next_attempt_at=time.time() + wait,
                    last_error=err_msg, error_kind=e.kind):
                logger.warning("job #%s scheduled for retry in %ss (%s): %s", jid, wait, e.kind, err_msg)
            else:
                logger.info("job #%s failed transiently after status changed (cancelled); not retrying", jid)
        else:
            kind = e.kind if (e.transient or e.kind != "transient") else "permanent"
            if _set(c, jid, status="failed", next_attempt_at=None, last_error=err_msg, error_kind=kind):
                logger.error("job #%s failed permanently (%s): %s", jid, kind, err_msg)
            else:
                logger.info("job #%s failed after status changed; preserving DB status", jid)
    except Exception as e:      # unreadable image, configuration problem, bug: keep the job, stop retrying
        err_msg = f"{type(e).__name__}: {e}"[:MAX_LAST_ERROR_CHARS]
        kind = "config" if "provider" in str(e).lower() else "error"
        if _set(c, jid, status="failed", next_attempt_at=None, last_error=err_msg, error_kind=kind):
            logger.exception("job #%s failed (%s): %s", jid, kind, err_msg)
        else:
            logger.info("job #%s errored after status changed; preserving DB status", jid)
    return get(jid, c)


def delete_job_files(jid: int) -> None:
    """Explicit clean-up only (never called automatically)."""
    shutil.rmtree(job_dir(jid), ignore_errors=True)


def worker_seen(name: str, pid: int, conn=None) -> None:
    (conn or opsdb.connect()).execute("INSERT INTO workers(name, pid, last_seen) VALUES (?,?,?) "
                                      "ON CONFLICT(name) DO UPDATE SET pid=excluded.pid, last_seen=excluded.last_seen",
                                      (name, pid, time.time()))


def workers_alive(within_s: float = 30, conn=None) -> list[dict]:
    return [dict(r) for r in (conn or opsdb.connect()).execute(
        "SELECT * FROM workers WHERE last_seen >= ?", (time.time() - within_s,))]
