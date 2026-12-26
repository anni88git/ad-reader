"""Reliability layer: provider chain, retries, usage logging, persistent recoverable jobs.
All model calls are faked - no network, no cost."""
import json
import pickle
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from adreader import jobs, opsdb, providers, usage, vlm
from adreader.ocr import OCRLine, OCRResult, normalize_text, script_of
from adreader.preprocess import ImageQuality
from adreader.providers import Provider
from adreader.vlm import AllProvidersFailed, ProviderError, VLMClient

EXTRACT_JSON = json.dumps({"brand": {"value": "Kia", "evidence": "Kia"},
                           "headline": {"value": "Superior tech", "evidence": "Superior tech"}})
VERIFY_JSON = json.dumps({"brand": "Kia", "headline": "Superior tech"})


class HTTPErr(Exception):
    def __init__(self, code):
        super().__init__(f"http {code}")
        self.status_code = code


class APITimeoutError(Exception):
    pass


def _reply(text, tin=1000, tout=200):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")],
                           usage=SimpleNamespace(prompt_tokens=tin, completion_tokens=tout))


class FakeAPI:
    """Scripted behaviour per (provider, key index): list of outcomes, last one repeats."""
    def __init__(self, script):
        self.script, self.calls = script, []

    def for_client(self, name, key_idx):
        def create(model, messages, **kw):
            self.calls.append((name, key_idx, model))
            seq = self.script.get((name, key_idx)) or self.script.get(name) or ["ok"]
            n = sum(1 for c in self.calls if c[:2] == (name, key_idx))
            out = seq[min(n - 1, len(seq) - 1)]
            if isinstance(out, Exception):
                raise out
            text = VERIFY_JSON if "verifier" in model else EXTRACT_JSON
            return _reply(text)
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


@pytest.fixture()
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(opsdb, "OPS_DB", tmp_path / "ops.sqlite")
    monkeypatch.setattr(jobs, "JOBS_DIR", tmp_path / "jobs")
    usage._local.conn = None
    vlm._BREAKER.clear()
    monkeypatch.setattr(vlm.time, "sleep", lambda s: None)
    monkeypatch.setenv("KEY_A", "a1")
    monkeypatch.setenv("KEY_A2", "a2")
    monkeypatch.setenv("KEY_B", "b1")
    monkeypatch.delenv("ALLOW_UNVALIDATED_PROVIDERS", raising=False)
    monkeypatch.delenv("DISABLE_VERIFICATION", raising=False)
    monkeypatch.delenv("SKIP_VERIFICATION", raising=False)
    monkeypatch.delenv("NVIDIA_VERIFIER_MODEL", raising=False)
    monkeypatch.delenv("VLM_VERIFIER_MODEL", raising=False)
    yield tmp_path
    usage._local.conn = None


def provs(validated_b=True):
    return [Provider(name="A", base_url="https://a", api_key_env="KEY_A", backup_key_env="KEY_A2",
                     model="a-extractor", verifier_model="a-verifier", validated=True,
                     price_in_per_m=1.0, price_out_per_m=2.0),
            Provider(name="B", base_url="https://b", api_key_env="KEY_B", model="b-extractor",
                     verifier_model="b-verifier", validated=validated_b, price_in_per_m=0.5, price_out_per_m=1.0)]


def client(api, plist, **kw):
    c = VLMClient(providers=plist, timeout_s=5, retries_per_provider=1, **kw)
    c._client = lambda prov: api.for_client(prov.name, c._key_idx.get(prov.name, 0))
    return c


IMG = np.full((60, 60, 3), 255, np.uint8)


# ------------------------------------------------------------------ provider chain
def test_unvalidated_provider_is_never_used(env):
    chain, skipped = providers.production_chain(provs(validated_b=False))
    assert [p.name for p in chain] == ["A"] and "not validated" in skipped[0]
    api = FakeAPI({"A": [HTTPErr(503)]})
    c = client(api, provs(validated_b=False))
    with pytest.raises(ProviderError):
        c.ask([IMG], "x")
    assert {x[0] for x in api.calls} == {"A"}                     # B never called


def test_no_validated_provider_refuses_to_start(env):
    p = provs()
    for x in p:
        x.validated = False
    with pytest.raises(RuntimeError, match="No validated"):
        VLMClient(providers=p)


def test_fallback_to_next_validated_provider_and_usage_logged(env):
    api = FakeAPI({("A", 0): [HTTPErr(503)], ("A", 1): [HTTPErr(503)], "B": ["ok"]})
    c = client(api, provs())
    r = c.ask([IMG], "x")
    assert r.model == "b-extractor"
    rows = usage.summary()
    by = {(x["provider"], x["role"]): x for x in rows}
    assert by[("A", "extract")]["failures"] == 2 and by[("A", "extract")]["errors"] == {"server_error": 2}
    assert by[("B", "extract")]["ok"] == 1 and by[("B", "extract")]["cost_usd"] == pytest.approx(0.0007)


def test_backup_key_used_on_rate_limit_same_provider(env):
    api = FakeAPI({("A", 0): [HTTPErr(429)], ("A", 1): ["ok"]})
    r = client(api, provs()).ask([IMG], "x")
    assert r.model == "a-extractor" and api.calls[-1][:2] == ("A", 1)


def test_permanent_error_is_not_retried_or_routed(env):
    api = FakeAPI({"A": [HTTPErr(400)]})
    with pytest.raises(ProviderError) as e:
        client(api, provs()).ask([IMG], "x")
    assert not e.value.transient and len(api.calls) == 1


def test_all_providers_failed_is_transient(env):
    api = FakeAPI({"A": [APITimeoutError("t")], ("A", 1): [APITimeoutError("t")], "B": [APITimeoutError("t")]})
    with pytest.raises(AllProvidersFailed) as e:
        client(api, provs()).ask([IMG], "x")
    assert e.value.transient
    assert len(api.calls) == 4          # bounded: 2 attempts on A, 2 on B


def test_verifier_routes_to_verifier_models_only(env):
    api = FakeAPI({("A", 0): [HTTPErr(503)], ("A", 1): [HTTPErr(503)]})
    c = client(api, provs())
    r = c.ask([IMG], "x", model="a-verifier")
    assert r.model == "b-verifier"
    assert all("extractor" not in m for _, _, m in api.calls)


def test_verifier_equal_to_extractor_is_never_used_as_verifier(env):
    p = provs()
    p[1].verifier_model = p[1].model
    api = FakeAPI({("A", 0): [HTTPErr(503)], ("A", 1): [HTTPErr(503)]})
    with pytest.raises(ProviderError):
        client(api, p).ask([IMG], "x", model="a-verifier")
    assert ("B", 0, "b-extractor") not in api.calls


def test_circuit_breaker_skips_failing_provider(env):
    api = FakeAPI({("A", 0): [HTTPErr(503)], ("A", 1): [HTTPErr(503)], "B": ["ok"]})
    c = client(api, provs())
    for _ in range(3):
        c.ask([IMG], "x")
    n_a = sum(1 for x in api.calls if x[0] == "A")
    c.ask([IMG], "x")
    assert sum(1 for x in api.calls if x[0] == "A") == n_a       # breaker open: A skipped


# ------------------------------------------------------------------ jobs
def _ocr_cache(tmp_path):
    lines = []
    y = 10
    for text, h in (("Kia", 40), ("Superior tech", 30)):
        lines.append(OCRLine(text=text, norm=normalize_text(text), score=0.97, lang="latin", script=script_of(text),
                             box=[[10, y], [200, y], [200, y + h], [10, y + h]]))
        y += h + 10
    o = OCRResult(lines=lines, image=np.zeros((200, 400, 3), np.uint8), scale=1.0, deskew_deg=0.0,
                  quality=ImageQuality(400, 200, 500.0, 60.0, []), langs=("latin",), timings_s={"total": 0.1})
    p = tmp_path / "ocr.pkl"
    p.write_bytes(pickle.dumps(o))
    return str(p)


def _png():
    ok, b = cv2.imencode(".png", np.full((200, 400, 3), 255, np.uint8))
    return b.tobytes()


def _factory(api, plist):
    return lambda: client(api, plist)


def test_enqueue_preserves_image_and_dedupes(env):
    j1 = jobs.enqueue(_png(), "ad.png", {"x": 1})
    j2 = jobs.enqueue(_png(), "ad.png", {"x": 1})
    job = jobs.get(j1)
    assert j1 == j2 and job["status"] == "queued"
    assert open(job["input_path"], "rb").read() == _png()


def test_job_completes_and_reopens_without_model_calls(env):
    api = FakeAPI({})
    jid = jobs.enqueue(_png(), "ad.png", {"ocr_cache": _ocr_cache(env)})
    j = jobs.process_next("w", client_factory=_factory(api, provs()))
    assert j["status"] == "completed", j["last_error"]
    n = len(api.calls)
    out = jobs.load_output(jid)
    assert out.record.fields["brand"].value == "Kia" and len(api.calls) == n
    assert jobs.get(jid)["stage"] == "done"
    assert all(r["ok"] for r in usage.summary())


def test_outage_retries_with_backoff_then_resumes_without_repeating_extraction(env):
    # extraction succeeds, then every verifier call fails -> job waits for retry, extraction is kept
    api = FakeAPI({("A", 0): ["ok", HTTPErr(503)], ("A", 1): [HTTPErr(503)], "B": [HTTPErr(503)]})
    jid = jobs.enqueue(_png(), "ad.png", {"ocr_cache": _ocr_cache(env)})
    j = jobs.process_next("w", client_factory=_factory(api, provs()))
    assert j["status"] == "retrying" and j["next_attempt_at"] > time.time() + jobs.BACKOFF_S[0] - 3
    assert j["error_kind"] == "all_providers_failed"
    assert (jobs.job_dir(jid) / "raw.json").exists() and not (jobs.job_dir(jid) / "record.json").exists()
    extract_calls = sum(1 for c in api.calls if "extractor" in c[2])
    # provider recovers; make the job due now
    api.script = {}
    opsdb.connect().execute("UPDATE jobs SET next_attempt_at = 0 WHERE id = ?", (jid,))
    vlm._BREAKER.clear()
    j = jobs.process_next("w", client_factory=_factory(api, provs()))
    assert j["status"] == "completed"
    assert sum(1 for c in api.calls if "extractor" in c[2]) == extract_calls      # not paid twice


def test_all_attempts_fail_job_is_kept_and_can_be_retried(env):
    api = FakeAPI({"A": [HTTPErr(503)], ("A", 1): [HTTPErr(503)], "B": [HTTPErr(503)]})
    jid = jobs.enqueue(_png(), "ad.png", {"ocr_cache": _ocr_cache(env)})
    c = opsdb.connect()
    for _ in range(jobs.MAX_ATTEMPTS):
        c.execute("UPDATE jobs SET next_attempt_at = 0 WHERE id = ?", (jid,))
        vlm._BREAKER.clear()
        j = jobs.process_next("w", client_factory=_factory(api, provs()))
    assert j["status"] == "failed" and j["error_kind"] == "all_providers_failed"
    assert jobs.job_dir(jid).exists() and jobs.get(jid)["input_path"]
    jobs.retry(jid)
    assert jobs.get(jid)["status"] == "queued"
    api.script = {}
    vlm._BREAKER.clear()
    assert jobs.process_next("w", client_factory=_factory(api, provs()))["status"] == "completed"


def test_final_attempt_saves_record_without_verifier(env):
    """On the last attempt a verifier outage no longer blocks the record (pipeline behaviour)."""
    api = FakeAPI({("A", 0): ["ok", HTTPErr(503)], ("A", 1): [HTTPErr(503)], "B": [HTTPErr(503)]})
    jid = jobs.enqueue(_png(), "ad.png", {"ocr_cache": _ocr_cache(env)})
    opsdb.connect().execute("UPDATE jobs SET attempts = max_attempts - 1 WHERE id = ?", (jid,))
    j = jobs.process_next("w", client_factory=_factory(api, provs()))
    assert j["status"] == "completed"
    rec = jobs.load_output(jid).record
    assert any("verifier failed" in m for m in rec.models_used)


def test_stale_processing_job_is_recovered(env):
    jid = jobs.enqueue(_png(), "ad.png", {})
    jobs.claim("crashed-worker")
    opsdb.connect().execute("UPDATE jobs SET heartbeat_at = 0 WHERE id = ?", (jid,))
    assert jobs.recover_stale() == 1 and jobs.get(jid)["status"] == "retrying"


def test_claim_is_exclusive(env):
    jobs.enqueue(_png(), "ad.png", {})
    assert jobs.claim("w1") is not None and jobs.claim("w2") is None


def test_unreadable_image_fails_permanently_but_is_kept(env):
    jid = jobs.enqueue(b"not an image", "bad.png", {})
    j = jobs.process_next("w", client_factory=_factory(FakeAPI({}), provs()))
    assert j["status"] == "failed" and j["error_kind"] == "error" and jobs.job_dir(jid).exists()


# ------------------------------------------------------------------ phase 2 hardening tests
class DetailedHTTPErr(Exception):
    def __init__(self, code, message, body=None, headers=None):
        super().__init__(message)
        self.status_code = code
        self.body = body
        self.response = SimpleNamespace(
            text=json.dumps(body) if isinstance(body, (dict, list)) else (body or ""),
            headers=headers or {},
        )


def _single_prov(with_backup=False):
    return [Provider(name="A", base_url="https://a", api_key_env="KEY_A",
                     backup_key_env="KEY_A2" if with_backup else None,
                     model="a-extractor", verifier_model="a-verifier", validated=True)]


def test_timeout_config_defaults_and_clamps_to_45_60(env, monkeypatch):
    monkeypatch.delenv("VLM_TIMEOUT_S", raising=False)
    c = VLMClient(providers=_single_prov())
    assert c.timeout_s == 50.0
    assert (c.http_timeout.connect, c.http_timeout.read, c.http_timeout.write, c.http_timeout.pool) == (
        10.0, 50.0, 15.0, 10.0)

    monkeypatch.setenv("VLM_TIMEOUT_S", "5")
    assert VLMClient(providers=_single_prov()).timeout_s == 45.0
    monkeypatch.setenv("VLM_TIMEOUT_S", "300")
    assert VLMClient(providers=_single_prov()).timeout_s == 60.0
    monkeypatch.setenv("VLM_TIMEOUT_S", "55")
    c55 = VLMClient(providers=_single_prov())
    assert c55.timeout_s == 55.0 and c55.http_timeout.read == 55.0
    assert VLMClient(providers=_single_prov(), timeout_s=12).timeout_s == 45.0
    assert VLMClient(providers=_single_prov(), timeout_s=180).timeout_s == 60.0


def test_single_provider_circuit_breaker_trips_and_fails_fast(env):
    assert vlm.BREAKER_FAILS == 3 and vlm.BREAKER_OPEN_S == 120
    api = FakeAPI({"A": [HTTPErr(503)]})
    c = VLMClient(providers=_single_prov(), retries_per_provider=0)
    c._client = lambda prov: api.for_client(prov.name, c._key_idx.get(prov.name, 0))
    for _ in range(3):
        with pytest.raises(ProviderError) as err:
            c.ask([IMG], "x")
        assert err.value.transient and err.value.kind == "server_error"
    assert len(api.calls) == 3
    with pytest.raises(ProviderError) as err:
        c.ask([IMG], "x")
    assert not err.value.transient and err.value.kind == "circuit_open"
    assert "circuit_open" in str(err.value)
    assert len(api.calls) == 3          # skipped cleanly without calling upstream again


@pytest.mark.parametrize("code", [400, 401, 402, 403, 404, 413, 415, 422])
def test_single_provider_4xx_errors_fail_fast(env, code):
    api = FakeAPI({"A": [HTTPErr(code)]})
    with pytest.raises(ProviderError) as err:
        client(api, _single_prov(with_backup=False)).ask([IMG], "x")
    assert not err.value.transient
    assert len(api.calls) == 1


@pytest.mark.parametrize("code", [401, 402, 403, 404])
def test_multi_provider_failover_preserved_for_auth_and_404(env, code):
    api = FakeAPI({("A", 0): [HTTPErr(code)], ("A", 1): [HTTPErr(code)], "B": ["ok"]})
    r = client(api, provs()).ask([IMG], "x")
    assert r.model == "b-extractor"


def test_unknown_validation_and_content_block_errors_fail_fast(env):
    for exc, kind in [
        (RuntimeError("unexpected boom"), "RuntimeError"),
        (ValueError("bad schema"), "validation_error"),
    ]:
        api = FakeAPI({"A": [exc]})
        with pytest.raises(ProviderError) as err:
            client(api, _single_prov()).ask([IMG], "x")
        assert not err.value.transient and err.value.kind == kind
        assert len(api.calls) == 1

    def make_resp(choices):
        return SimpleNamespace(choices=choices, usage=None)

    for bad_reply in [
        make_resp([SimpleNamespace(message=SimpleNamespace(content="", refusal="policy"), finish_reason="stop")]),
        make_resp([SimpleNamespace(message=SimpleNamespace(content="blocked", refusal=None), finish_reason="content_filter")]),
    ]:
        c = client(FakeAPI({}), _single_prov())
        c._client = lambda prov, r=bad_reply: SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: r)))
        with pytest.raises(ProviderError) as err:
            c.ask([IMG], "x")
        assert not err.value.transient and err.value.kind == "content_blocked"


def test_empty_choices_and_none_content_are_retryable_empty_reply(env):
    for bad_reply in [
        SimpleNamespace(choices=[], usage=None),
        SimpleNamespace(choices=[SimpleNamespace(message=None, finish_reason="stop")], usage=None),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None, refusal=None), finish_reason="stop")], usage=None),
    ]:
        vlm._BREAKER.clear()
        calls = []
        c = client(FakeAPI({}), _single_prov())
        def create(**kw):
            calls.append(1)
            return bad_reply
        c._client = lambda prov: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with pytest.raises(ProviderError) as err:
            c.ask([IMG], "x")
        assert err.value.transient and err.value.kind == "empty_reply"
        assert len(calls) == 2


def test_nvidia_content_safety_503_no_backup_key_loop_and_logged(env, caplog):
    err_503 = DetailedHTTPErr(
        503,
        "Error code: 503 - content safety screening is temporarily unavailable",
        body={"error": {"message": "content safety screening is temporarily unavailable"}},
        headers={"x-request-id": "req-123", "nvcf-reqid": "nvcf-456", "nvcf-status": "errored"},
    )
    api = FakeAPI({"A": [err_503], ("A", 1): [err_503]})
    c = client(api, _single_prov(with_backup=True))
    with caplog.at_level("WARNING", logger="adreader.vlm"):
        with pytest.raises(ProviderError) as err:
            c.ask([IMG], "x")
    assert err.value.transient and err.value.kind == "content_safety_unavailable"
    assert len(api.calls) == 1          # no pointless inner retry or backup-key switch
    assert "503" in str(err.value) and "req-123" in str(err.value) and "nvcf-456" in str(err.value)
    assert "content safety screening is temporarily unavailable" in caplog.text

    rows = [dict(r) for r in opsdb.connect().execute("SELECT * FROM usage ORDER BY id")]
    assert len(rows) == 1
    assert rows[0]["http_status"] == 503
    assert rows[0]["error_type"] == "content_safety_unavailable"
    assert "req-123" in rows[0]["error_message"] and "nvcf-456" in rows[0]["error_message"]
    assert "content safety screening is temporarily unavailable" in rows[0]["response_body"]

    # Bounded body (~2KB)
    big_err = DetailedHTTPErr(502, "bad gateway", body="x" * 5000, headers={"x-request-id": "big-1"})
    api2 = FakeAPI({"A": [big_err]})
    c2 = client(api2, _single_prov())
    with pytest.raises(ProviderError):
        c2.ask([IMG], "x", retries=0)
    last_row = dict(opsdb.connect().execute("SELECT * FROM usage ORDER BY id DESC LIMIT 1").fetchone())
    assert len(last_row["response_body"]) == vlm.MAX_ERROR_BODY_CHARS
    assert len(last_row["error_message"]) <= vlm.MAX_ERROR_BODY_CHARS


def test_opsdb_migrates_legacy_schema_safely(tmp_path):
    import sqlite3
    db_path = tmp_path / "legacy_ops.sqlite"
    raw = sqlite3.connect(db_path)
    raw.executescript("""
        CREATE TABLE jobs (
            id INTEGER PRIMARY KEY, status TEXT NOT NULL, stage TEXT, name TEXT NOT NULL,
            input_path TEXT NOT NULL, dedupe_key TEXT, options TEXT NOT NULL DEFAULT '{}',
            attempts INTEGER NOT NULL DEFAULT 0, max_attempts INTEGER NOT NULL DEFAULT 4,
            next_attempt_at REAL, last_error TEXT, error_kind TEXT, worker TEXT,
            heartbeat_at REAL, created_at REAL NOT NULL, updated_at REAL NOT NULL, completed_at REAL
        );
        CREATE TABLE usage (
            id INTEGER PRIMARY KEY, ts REAL NOT NULL, provider TEXT NOT NULL, model TEXT NOT NULL,
            role TEXT, job_id INTEGER, ok INTEGER NOT NULL, error_type TEXT, http_status INTEGER,
            latency_s REAL, tokens_in INTEGER, tokens_out INTEGER, cost_usd REAL
        );
        CREATE TABLE workers (name TEXT PRIMARY KEY, pid INTEGER, last_seen REAL);
    """)
    raw.close()
    conn = opsdb.connect(db_path)
    job_cols = {r["name"] for r in conn.execute("PRAGMA table_info(jobs)")}
    usage_cols = {r["name"] for r in conn.execute("PRAGMA table_info(usage)")}
    assert "attempt_started_at" in job_cols
    assert {"error_message", "response_body"} <= usage_cols
    # idempotent on second connect
    opsdb.connect(db_path).close()
    conn.close()


def test_ask_wall_clock_budget_stops_retries(env):
    api = FakeAPI({"A": [HTTPErr(503)]})
    c = client(api, _single_prov())
    with pytest.raises(ProviderError):
        c.ask([IMG], "x", deadline=time.monotonic() + 0.5)
    assert len(api.calls) == 0


def test_extract_repair_respects_shared_deadline(env, monkeypatch):
    from adreader import extract as ext_mod
    calls = []

    class StubClient:
        ask_budget_s = 45.0
        def ask(self, *args, deadline=None, **kw):
            calls.append(deadline)
            return vlm.VLMReply("not valid json at all", "stub-m", 0.1, 10, 10)

    monkeypatch.setattr(ext_mod.time, "monotonic", lambda: 100.0)
    with pytest.raises(ValueError):
        ext_mod.extract(IMG, None, client=StubClient())
    assert len(calls) == 2 and calls[0] == calls[1] == 145.0


def test_cancel_vs_worker_race_never_overwrites_cancelled(env, monkeypatch):
    jid = jobs.enqueue(_png(), "ad.png", {"ocr_cache": _ocr_cache(env)})

    def fake_run_ok(job, client_factory=None, conn=None, final_attempt=False):
        jobs.cancel(job["id"])          # user cancels mid-flight
        return None

    monkeypatch.setattr(jobs, "run_job", fake_run_ok)
    j = jobs.process_next("w")
    assert j["status"] == "failed" and j["error_kind"] == "cancelled" and j["last_error"] == "cancelled by user"

    jobs.retry(jid)
    def fake_run_err(job, client_factory=None, conn=None, final_attempt=False):
        jobs.cancel(job["id"])
        raise ProviderError("503 outage", transient=True, kind="content_safety_unavailable")

    monkeypatch.setattr(jobs, "run_job", fake_run_err)
    j2 = jobs.process_next("w")
    assert j2["status"] == "failed" and j2["error_kind"] == "cancelled" and j2["last_error"] == "cancelled by user"


def test_recover_stale_marks_failed_at_max_attempts(env):
    j1 = jobs.enqueue(_png(), "ad1.png", {})
    jobs.claim("w1")
    c = opsdb.connect()
    c.execute("UPDATE jobs SET heartbeat_at = 0, attempts = max_attempts WHERE id = ?", (j1,))
    assert jobs.recover_stale() == 1
    row = jobs.get(j1)
    assert row["status"] == "failed" and row["error_kind"] == "stale"
    assert "max attempts reached" in row["last_error"]


def test_retry_resets_attempt_state_and_preserves_created_at(env):
    jid = jobs.enqueue(_png(), "ad.png", {"ocr_cache": _ocr_cache(env)})
    created = jobs.get(jid)["created_at"]
    api = FakeAPI({"A": [HTTPErr(503)]})
    assert jobs.MAX_ATTEMPTS == 3 and jobs.BACKOFF_S == [10, 30]
    c = opsdb.connect()
    expected_waits = [10, 30]
    for i, wait in enumerate(expected_waits, 1):
        c.execute("UPDATE jobs SET next_attempt_at = 0 WHERE id = ?", (jid,))
        vlm._BREAKER.clear()
        t0 = time.time()
        j = jobs.process_next("w", client_factory=_factory(api, _single_prov()))
        assert j["status"] == "retrying" and j["attempts"] == i
        assert t0 + wait - 2 <= j["next_attempt_at"] <= t0 + wait + 5
        assert j["attempt_started_at"] is not None
    # test retry_now clears backoff
    assert jobs.retry_now(jid) is True
    assert jobs.get(jid)["next_attempt_at"] is None
    # final attempt (3) -> terminal failed
    vlm._BREAKER.clear()
    j = jobs.process_next("w", client_factory=_factory(api, _single_prov()))
    assert j["status"] == "failed" and j["attempts"] == 3 and j["last_error"]
    # manual retry resets attempt fields and clears stale error, keeps created_at
    jobs.retry(jid)
    r = jobs.get(jid)
    assert r["status"] == "queued" and r["attempts"] == 0
    assert r["next_attempt_at"] is None and r["error_kind"] is None
    assert r["last_error"] is None and r["attempt_started_at"] is None
    assert r["created_at"] == created


def test_timeout_uses_openai_timeout_type(env):
    import openai
    c = VLMClient(providers=_single_prov())
    assert isinstance(c.http_timeout, openai.Timeout)
    built = vlm._build_timeout(52.0)
    assert isinstance(built, openai.Timeout)
    assert (built.connect, built.read, built.write, built.pool) == (10.0, 52.0, 15.0, 10.0)


def test_extra_body_only_for_nemotron(env):
    c = VLMClient(providers=_single_prov())
    assert c._extra_body("nvidia/nemotron-3.5-super-vl-120b-a12b") == {
        "chat_template_kwargs": {"enable_thinking": False}
    }
    assert c._extra_body("meta-llama/llama-4-scout-17b-16e-instruct") == {}
    assert c._extra_body("meta-llama/llama-4-maverick-17b-128e-instruct") == {}
    assert c._extra_body("qwen/qwen3.8-27b") == {}
    assert c._extra_body("gemini-2.5-flash") == {}
    assert c._extra_body("gpt-4.1") == {}
    assert c._extra_body("qwen3-vl-plus") == {}


@pytest.mark.parametrize("exc", [TypeError("Invalid timeout"), HTTPErr(422)])
def test_multi_provider_failover_on_validation_error(env, exc):
    api = FakeAPI({("A", 0): [exc], ("A", 1): [exc], "B": ["ok"]})
    r = client(api, provs()).ask([IMG], "x")
    assert r.model == "b-extractor"


def test_providers_json_and_vlm_backend_fallbacks(env, monkeypatch):
    from adreader import config
    loaded = providers.load_providers()
    assert [p.name for p in loaded] == ["nvidia-trial", "groq-fallback", "hf-fallback"]
    assert all(p.verifier_model is None for p in loaded)
    monkeypatch.setenv("NVIDIA_API_KEY", "nv-test")
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("ALLOW_UNVALIDATED_PROVIDERS", raising=False)
    chain, skipped = providers.production_chain(loaded)
    assert [p.name for p in chain] == ["nvidia-trial"]
    assert any("groq-fallback" in s and "not validated" in s for s in skipped)
    assert any("hf-fallback" in s and "not validated" in s for s in skipped)

    # Even with ALLOW_UNVALIDATED_PROVIDERS=1, fallbacks are skipped when their keys are unset
    monkeypatch.setenv("ALLOW_UNVALIDATED_PROVIDERS", "1")
    chain_nokey, skipped_nokey = providers.production_chain(loaded)
    assert [p.name for p in chain_nokey] == ["nvidia-trial"]
    assert any("GROQ_API_KEY" in s for s in skipped_nokey)
    assert any("HF_TOKEN" in s for s in skipped_nokey)

    # Enable groq-fallback alone
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test")
    chain_groq, _ = providers.production_chain(loaded)
    assert [p.name for p in chain_groq] == ["nvidia-trial", "groq-fallback"]

    # Enable hf-fallback as third provider in chain order
    monkeypatch.setenv("HF_TOKEN", "hf-test")
    chain_all, skipped_all = providers.production_chain(loaded)
    assert [p.name for p in chain_all] == ["nvidia-trial", "groq-fallback", "hf-fallback"]
    assert skipped_all == []

    monkeypatch.setenv("VLM_BACKEND", "groq")
    assert config.vlm_config().model == "qwen/qwen3.8-27b"
    monkeypatch.setenv("VLM_BACKEND", "hf")
    assert config.vlm_config().model == "Qwen/Qwen2.5-VL-72B-Instruct"
    monkeypatch.setenv("VLM_BACKEND", "gemini")
    assert config.vlm_config().model == "gemini-2.5-flash"
    monkeypatch.setenv("VLM_BACKEND", "openai")
    assert config.vlm_config().model == "gpt-4.1"


def test_env_overrides_providers_json_verifier(env, tmp_path, monkeypatch):
    cfg_path = tmp_path / "providers.json"
    cfg_path.write_text(json.dumps([{
        "name": "nvidia-trial",
        "base_url": "https://integrate.api.nvidia.com/v1",
        "api_key_env": "KEY_A",
        "model": "nvidia/nemotron-3.5-super-vl-120b-a12b",
        "verifier_model": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
        "validated": True,
    }]), encoding="utf-8")

    # Empty string disables verification even when providers.json sets verifier_model
    monkeypatch.setenv("NVIDIA_VERIFIER_MODEL", "")
    assert providers.load_providers(cfg_path)[0].verifier_model is None

    # Non-empty env var overrides providers.json
    monkeypatch.setenv("NVIDIA_VERIFIER_MODEL", "custom/verifier-model")
    assert providers.load_providers(cfg_path)[0].verifier_model == "custom/verifier-model"

    # DISABLE_VERIFICATION=1 wins even over non-empty NVIDIA_VERIFIER_MODEL
    monkeypatch.setenv("DISABLE_VERIFICATION", "1")
    assert providers.load_providers(cfg_path)[0].verifier_model is None

    # SKIP_VERIFICATION=1 also disables
    monkeypatch.delenv("DISABLE_VERIFICATION", raising=False)
    monkeypatch.setenv("SKIP_VERIFICATION", "1")
    assert providers.load_providers(cfg_path)[0].verifier_model is None


def test_429_retry_after_and_multi_provider_immediate_failover(env):
    # Single-provider 429 with Retry-After header -> no tight-loop retry, sets retry_after_s
    err_429 = DetailedHTTPErr(
        429,
        "Error code: 429 - Request too large for model qwen/qwen3.8-27b on_demand",
        body={"error": {"message": "Request too large for model qwen/qwen3.8-27b"}},
        headers={"retry-after": "37", "x-request-id": "req_429"},
    )
    api = FakeAPI({"A": [err_429]})
    c = client(api, _single_prov())
    with pytest.raises(ProviderError) as err:
        c.ask([IMG], "x")
    assert err.value.transient and err.value.kind == "rate_limit"
    assert err.value.retry_after_s == pytest.approx(37.0)
    assert len(api.calls) == 1          # did not tight-loop inside TPM window

    # Job queue honors retry_after_s when scheduling next_attempt_at
    jid = jobs.enqueue(_png(), "ad.png", {"ocr_cache": _ocr_cache(env)})
    t0 = time.time()
    j = jobs.process_next("w", client_factory=_factory(api, _single_prov()))
    assert j["status"] == "retrying"
    assert j["next_attempt_at"] >= t0 + 35.0

    # Multi-provider 429 -> fails over immediately to B without retrying A
    vlm._BREAKER.clear()
    api2 = FakeAPI({("A", 0): [err_429], "B": ["ok"]})
    c2 = client(api2, provs())
    r = c2.ask([IMG], "x")
    assert r.model == "b-extractor"
    assert [x[0] for x in api2.calls] == ["A", "B"]


def test_groq_token_footprint_downscale_and_max_tokens(env):
    captured = {}
    groq = [Provider(name="groq-fallback", base_url="https://api.groq.com/openai/v1",
                     api_key_env="KEY_A", model="qwen/qwen3.8-27b", validated=True)]
    c = VLMClient(providers=groq, retries_per_provider=0)

    def create(model, messages, **kw):
        captured["max_tokens"] = kw.get("max_tokens")
        captured["url_len"] = len(messages[0]["content"][0]["image_url"]["url"])
        return _reply(EXTRACT_JSON)

    c._client = lambda prov: SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    big_img = np.random.default_rng(0).integers(0, 255, (2000, 1500, 3), dtype=np.uint8)
    c.ask([big_img], "x", max_tokens=12000, max_side=2048)
    assert captured["max_tokens"] == vlm.GROQ_MAX_TOKENS_EXTRACT
    # 1024px @ q80 should be dramatically smaller than 2000px @ q92
    import base64
    full_len = len(base64.b64encode(vlm.pp.to_jpeg_bytes(big_img, max_long_side=2048, quality=92)).decode())
    assert captured["url_len"] < full_len * 0.5
