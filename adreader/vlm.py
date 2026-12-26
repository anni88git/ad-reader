"""Thin client for OpenAI-compatible vision-language endpoints (NVIDIA API Catalog, vLLM on
Kaggle, DashScope). Handles image encoding, 'thinking' switches, retries and robust JSON parsing."""
from __future__ import annotations

import base64
import datetime as dt
import email.utils
import json
import logging
import os
import re
import time
from dataclasses import dataclass

import numpy as np
from openai import APIConnectionError, APITimeoutError, OpenAI, Timeout as OpenAITimeout

from . import preprocess as pp
from .config import VLMConfig, verification_disabled, vlm_config

logger = logging.getLogger(__name__)

MIN_TIMEOUT_S = 45.0
DEFAULT_TIMEOUT_S = 50.0
MAX_TIMEOUT_S = 60.0
CONNECT_TIMEOUT_S = 10.0
WRITE_TIMEOUT_S = 15.0
POOL_TIMEOUT_S = 10.0

DEFAULT_ASK_BUDGET_S = 90.0
MAX_ASK_BUDGET_S = 120.0
MAX_ERROR_BODY_CHARS = 2048

NVIDIA_SAFETY_UNAVAILABLE_MSG = "content safety screening is temporarily unavailable"

GROQ_MAX_SIDE = 1024
GROQ_JPEG_QUALITY = 80
GROQ_MAX_TOKENS_EXTRACT = 1500
MIN_RATE_LIMIT_WAIT_S = 20.0
TPM_RATE_LIMIT_WAIT_S = 25.0
MAX_RETRY_AFTER_S = 60.0


@dataclass
class VLMReply:
    text: str
    model: str
    seconds: float
    tokens_in: int | None = None
    tokens_out: int | None = None


class ProviderError(RuntimeError):
    """A model call failed. `transient` errors (timeout, rate limit, 5xx, empty reply) are worth
    retrying later; permanent ones (bad request, content block, validation, unknown) are not."""
    def __init__(self, msg: str, transient: bool = True, kind: str = "transient",
                 retry_after_s: float | None = None):
        super().__init__(msg)
        self.transient = transient
        self.kind = kind
        self.retry_after_s = retry_after_s


class AllProvidersFailed(ProviderError):
    def __init__(self, msg: str, retry_after_s: float | None = None):
        super().__init__(msg, transient=True, kind="all_providers_failed", retry_after_s=retry_after_s)


class EmptyReply(RuntimeError):
    pass


class ContentBlocked(RuntimeError):
    pass


def _clamp_timeout(raw: float) -> float:
    return max(MIN_TIMEOUT_S, min(MAX_TIMEOUT_S, float(raw)))


def _build_timeout(read_s: float) -> OpenAITimeout:
    return OpenAITimeout(
        connect=CONNECT_TIMEOUT_S,
        read=float(read_s),
        write=WRITE_TIMEOUT_S,
        pool=POOL_TIMEOUT_S,
    )


def _parse_retry_after(headers) -> float | None:
    """Parse HTTP Retry-After header (seconds or HTTP-date), clamped to [1, MAX_RETRY_AFTER_S]."""
    if headers is None or not hasattr(headers, "get"):
        return None
    raw = None
    for key in ("retry-after", "Retry-After"):
        raw = headers.get(key)
        if raw:
            break
    if not raw:
        return None
    s = str(raw).strip()
    try:
        secs = float(s)
    except ValueError:
        try:
            parsed = email.utils.parsedate_to_datetime(s)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=dt.timezone.utc)
            secs = (parsed - dt.datetime.now(dt.timezone.utc)).total_seconds()
        except (TypeError, ValueError):
            return None
    return max(1.0, min(MAX_RETRY_AFTER_S, secs))


def _is_groq_provider(prov) -> bool:
    return "groq" in (prov.name or "").lower() or "api.groq.com" in (prov.base_url or "").lower()


def _is_request_too_large_429(code: int | None, message: str, body: str) -> bool:
    if code != 429:
        return False
    combined = f"{message} {body}".lower()
    return any(tok in combined for tok in ("request too large", "tokens per minute", "tpm", "on_demand"))


def _extract_error_details(e: Exception) -> dict:
    """Pull raw HTTP status, request IDs, Retry-After, exception text, and bounded body (<= ~2 KB)."""
    code = getattr(e, "status_code", None)
    resp = getattr(e, "response", None)
    req_ids: dict[str, str] = {}
    headers = getattr(resp, "headers", None)
    retry_after_s = _parse_retry_after(headers)
    if headers is not None and hasattr(headers, "get"):
        for h in ("x-request-id", "nvcf-reqid", "nvcf-status", "retry-after"):
            val = headers.get(h)
            if val:
                req_ids[h] = str(val)
    body = ""
    resp_text = getattr(resp, "text", None)
    if isinstance(resp_text, str) and resp_text.strip():
        body = resp_text.strip()
    else:
        raw_body = getattr(e, "body", None)
        if raw_body is not None:
            if isinstance(raw_body, (dict, list)):
                try:
                    body = json.dumps(raw_body, ensure_ascii=False)
                except TypeError:
                    body = str(raw_body)
            else:
                body = str(raw_body)
    body = body[:MAX_ERROR_BODY_CHARS]
    message = str(e)[:MAX_ERROR_BODY_CHARS]
    return {
        "status_code": code,
        "req_ids": req_ids,
        "retry_after_s": retry_after_s,
        "body": body,
        "message": message,
        "exc_type": type(e).__name__,
    }


def _classify(e: Exception, multi_provider: bool = False) -> tuple[str, int | None, bool]:
    """(error_type, http_status, transient)."""
    details = _extract_error_details(e)
    code = details["status_code"]
    name = details["exc_type"]
    combined = f"{details['message']} {details['body']}".lower()
    if isinstance(e, ContentBlocked):
        return "content_blocked", code, False
    if NVIDIA_SAFETY_UNAVAILABLE_MSG in combined and code in (503, None):
        return "content_safety_unavailable", code or 503, True
    if code in (401, 402, 403):
        # Only retryable across alternate providers; fail fast on a single-provider setup.
        return "auth_or_quota", code, bool(multi_provider)
    if code == 429:
        return "rate_limit", code, True
    if code is not None and code >= 500:
        return "server_error", code, True
    if code == 404:
        return "model_not_found", code, bool(multi_provider)
    if code == 413:
        return "payload_too_large", code, False
    if code == 415:
        return "unsupported_media_type", code, False
    if code == 422:
        return "validation_error", code, bool(multi_provider)
    if code is not None:
        return "bad_request", code, False
    if "Timeout" in name or isinstance(e, (TimeoutError, APITimeoutError)):
        return "timeout", None, True
    if "Connection" in name or isinstance(e, (ConnectionError, APIConnectionError)):
        return "connection", None, True
    if isinstance(e, EmptyReply):
        return "empty_reply", None, True
    if isinstance(e, (ValueError, TypeError)) or "Validation" in name:
        return "validation_error", None, bool(multi_provider)
    return name, None, False


# circuit breaker shared by all clients in this process: provider -> [consecutive failures, open until]
_BREAKER: dict[str, list] = {}
BREAKER_FAILS, BREAKER_OPEN_S = 3, 120


def _breaker_open(name: str) -> bool:
    st = _BREAKER.get(name)
    return bool(st and st[1] > time.time())


def _breaker_record(name: str, ok: bool) -> None:
    st = _BREAKER.setdefault(name, [0, 0.0])
    if ok:
        st[0], st[1] = 0, 0.0
    else:
        st[0] += 1
        if st[0] >= BREAKER_FAILS:
            st[1] = time.time() + BREAKER_OPEN_S


def _env_float(k: str, d: float) -> float:
    try:
        return float(os.getenv(k, d))
    except ValueError:
        return d


class VLMClient:
    """Same interface as before (`ask`). Calls go through a chain of VALIDATED providers
    (adreader/providers.py) with a bounded timeout, bounded retries per provider, a circuit breaker
    (enforced for single-provider setups too), a one-time switch to the provider's backup key on
    rate-limit / multi-provider auth errors, a wall-clock ask budget, and a usage log row (with raw
    upstream error body) for every attempt (adreader/usage.py).

    VLMClient(cfg) with an explicit VLMConfig = a single provider (benchmarks / scripts)."""

    def __init__(self, cfg: VLMConfig | None = None, providers: list | None = None,
                 timeout_s: float | None = None, retries_per_provider: int | None = None,
                 ask_budget_s: float | None = None):
        from .providers import Provider, production_chain
        raw_timeout = timeout_s if timeout_s is not None else _env_float("VLM_TIMEOUT_S", DEFAULT_TIMEOUT_S)
        self.timeout_s = _clamp_timeout(raw_timeout)
        self.http_timeout = _build_timeout(self.timeout_s)
        raw_budget = ask_budget_s if ask_budget_s is not None else _env_float("VLM_ASK_BUDGET_S", DEFAULT_ASK_BUDGET_S)
        self.ask_budget_s = max(self.timeout_s, min(MAX_ASK_BUDGET_S, float(raw_budget)))
        self.retries = int(retries_per_provider if retries_per_provider is not None
                           else _env_float("VLM_RETRIES_PER_PROVIDER", 1))
        if cfg is not None:
            self.cfg = cfg
            self.providers = [Provider(name=cfg.backend, base_url=cfg.base_url, api_key_env="",
                                       model=cfg.model, verifier_model=cfg.verifier_model, validated=True)]
            self._keys = {cfg.backend: [k for k in (cfg.api_key, cfg.backup_api_key) if k]}
            self.skipped: list[str] = []
        else:
            self.providers, self.skipped = production_chain(providers)
            if not self.providers:
                raise RuntimeError("No validated inference provider available: "
                                   + "; ".join(self.skipped or ["none configured"]))
            p0 = self.providers[0]
            self.cfg = VLMConfig(backend=p0.name, base_url=p0.base_url, api_key=p0.api_key, model=p0.model,
                                 verifier_model=p0.verifier_model, backup_api_key=p0.backup_key)
            self._keys = {p.name: [k for k in (p.api_key, p.backup_key) if k] for p in self.providers}
        if not self.cfg.model:
            raise RuntimeError(f"No model configured for provider '{self.cfg.backend}'")
        if not self._keys.get(self.providers[0].name):
            raise RuntimeError(f"No API key configured for provider '{self.providers[0].name}' (see .env)")
        self._clients: dict[tuple[str, int], OpenAI] = {}
        self._key_idx: dict[str, int] = {}

    def _client(self, prov) -> OpenAI:
        i = self._key_idx.get(prov.name, 0)
        k = (prov.name, i)
        if k not in self._clients:
            self._clients[k] = OpenAI(base_url=prov.base_url, api_key=self._keys[prov.name][i],
                                      timeout=self.http_timeout, max_retries=0)
        return self._clients[k]

    def _extra_body(self, model: str) -> dict:
        # NVIDIA Nemotron reasoning models spend the token budget "thinking" and return empty
        # content for extraction tasks; Gemini / OpenAI / other endpoints must not receive this.
        if "nemotron" in model.lower():
            return {"chat_template_kwargs": {"enable_thinking": False}}
        return {}

    def _route(self, model: str | None) -> list[tuple]:
        """[(provider, model, role)] in order. No model -> extraction role on every provider;
        the verifier model -> verifier role on every provider; any other explicit model
        (benchmark override) -> that model on the first provider only."""
        p0 = self.providers[0]
        if model is None or model == p0.model:
            role = "extract"
        elif model == p0.verifier_model:
            if verification_disabled():
                return []
            role = "verify"
        else:
            return [(p0, model, "other")]
        out = []
        for p in self.providers:
            m = p.model_for(role)
            if m and not (role == "verify" and m == p.model):     # never verify with the extractor itself
                out.append((p, m, role))
        return out

    def _build_messages(self, images: list[np.ndarray], prompt: str, system: str | None,
                        max_side: int, quality: int = 92) -> list[dict]:
        content = []
        for img in images:
            b64 = base64.b64encode(pp.to_jpeg_bytes(img, max_long_side=max_side, quality=quality)).decode()
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        content.append({"type": "text", "text": prompt})
        return ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": content}]

    def ask(self, images: list[np.ndarray], prompt: str, system: str | None = None,
            model: str | None = None, max_tokens: int = 4096, max_side: int = 2048,
            retries: int | None = None, deadline: float | None = None) -> VLMReply:
        from . import usage
        n_retry = self.retries if retries is None else min(retries, self.retries)
        ask_deadline = deadline if deadline is not None else (time.monotonic() + self.ask_budget_s)
        errors: list[str] = []
        route = self._route(model)
        if not route:
            raise ProviderError("verification disabled (no verifier route)",
                                transient=False, kind="verification_disabled")
        multi_provider = len(route) > 1
        breaker_skipped = 0
        budget_exhausted = False
        last_transient = True
        last_kind = "transient"
        last_retry_after: float | None = None
        msg_cache: dict[tuple[int, int], list[dict]] = {}
        for idx, (prov, m, role) in enumerate(route):
            has_next_provider = idx + 1 < len(route)
            if _breaker_open(prov.name):
                rem = max(0, int(_BREAKER[prov.name][1] - time.time()))
                msg = (f"{prov.name}: skipped (circuit_open after {BREAKER_FAILS} consecutive failures; "
                       f"retry in {rem} s)")
                logger.warning("VLM call skipped: %s", msg)
                errors.append(msg)
                breaker_skipped += 1
                continue
            # Lower token footprint on Groq free-tier to stay under TPM / request-size limits.
            is_groq = _is_groq_provider(prov)
            eff_max_side = min(max_side, GROQ_MAX_SIDE) if is_groq else max_side
            eff_quality = GROQ_JPEG_QUALITY if is_groq else 92
            eff_max_tokens = min(max_tokens, GROQ_MAX_TOKENS_EXTRACT) if (is_groq and role == "extract") else max_tokens
            cache_key = (eff_max_side, eff_quality)
            if cache_key not in msg_cache:
                msg_cache[cache_key] = self._build_messages(images, prompt, system, eff_max_side, eff_quality)
            messages = msg_cache[cache_key]
            attempt = 0
            while attempt <= n_retry:
                remaining = ask_deadline - time.monotonic()
                if remaining <= 1.0:
                    budget_exhausted = True
                    msg = f"{prov.name}/{m}: wall_clock_budget exhausted ({self.ask_budget_s:.0f}s limit)"
                    logger.warning("VLM ask stopped: %s", msg)
                    errors.append(msg)
                    break
                t = time.perf_counter()
                try:
                    sampling = {"temperature": 0, "top_p": 1}
                    if "kimi" in m.lower():          # provider pins these for Kimi models
                        sampling = {"temperature": 0.6, "top_p": 0.95}
                    call_timeout = _build_timeout(min(self.timeout_s, remaining))
                    r = self._client(prov).chat.completions.create(
                        model=m, messages=messages, **sampling,
                        max_tokens=eff_max_tokens, extra_body=self._extra_body(m) or None,
                        timeout=call_timeout)
                    choices = getattr(r, "choices", None) or []
                    if not choices:
                        raise EmptyReply("empty response (no choices returned)")
                    choice = choices[0]
                    finish_reason = getattr(choice, "finish_reason", None)
                    msg_obj = getattr(choice, "message", None)
                    if msg_obj is None:
                        raise EmptyReply(f"empty response (message is None, finish_reason={finish_reason})")
                    refusal = getattr(msg_obj, "refusal", None)
                    if refusal:
                        raise ContentBlocked(
                            f"model refused request (finish_reason={finish_reason}): {str(refusal)[:500]}")
                    if finish_reason == "content_filter":
                        raise ContentBlocked("content blocked by upstream filter (finish_reason=content_filter)")
                    raw_text = getattr(msg_obj, "content", None)
                    text = (raw_text if isinstance(raw_text, str) else str(raw_text)) if raw_text is not None else ""
                    if not text.strip():
                        raise EmptyReply(f"empty response (finish_reason={finish_reason})")
                    u = getattr(r, "usage", None)
                    ti, to = getattr(u, "prompt_tokens", None), getattr(u, "completion_tokens", None)
                    sec = round(time.perf_counter() - t, 2)
                    usage.log(prov.name, m, role, True, latency_s=sec, tokens_in=ti, tokens_out=to,
                              cost_usd=prov.cost(ti, to))
                    _breaker_record(prov.name, True)
                    return VLMReply(text, m, sec, ti, to)
                except Exception as e:
                    sec = round(time.perf_counter() - t, 2)
                    details = _extract_error_details(e)
                    etype, code, transient = _classify(e, multi_provider=multi_provider)
                    last_transient, last_kind = transient, etype
                    req_info = " ".join(f"{k}={v}" for k, v in details["req_ids"].items())
                    body_text = details["body"]
                    err_line = (
                        f"{prov.name}/{m}: {etype}"
                        f"{' HTTP ' + str(code) if code is not None else ''}"
                        f" [{details['exc_type']}]"
                        f"{' (' + req_info + ')' if req_info else ''}"
                        f": {details['message']}"
                    )
                    if body_text and body_text not in details["message"]:
                        err_line += f" | body={body_text}"
                    err_line = err_line[:MAX_ERROR_BODY_CHARS]
                    logger.warning(
                        "VLM call failed (%s/%s role=%s latency=%.2fs status=%s req=%s exc=%s kind=%s "
                        "transient=%s): message=%s body=%s",
                        prov.name, m, role, sec, code, req_info or "-", details["exc_type"],
                        etype, transient, details["message"], body_text or "-",
                    )
                    usage.log(prov.name, m, role, False, error_type=etype, http_status=code,
                              error_message=err_line, response_body=body_text or None, latency_s=sec)
                    errors.append(err_line)
                    too_large_429 = _is_request_too_large_429(code, details["message"], body_text)
                    if etype in ("rate_limit", "auth_or_quota") and not too_large_429:
                        i = self._key_idx.get(prov.name, 0)
                        if i + 1 < len(self._keys[prov.name]) and (ask_deadline - time.monotonic()) > 1.0:
                            self._key_idx[prov.name] = i + 1
                            logger.info("switching to backup key for provider %s after %s", prov.name, etype)
                            continue
                    if not transient:
                        raise ProviderError("; ".join(errors), transient=False, kind=etype)
                    # Record provider outage failures per failed attempt so breaker trips after BREAKER_FAILS.
                    if etype != "auth_or_quota" and etype != "model_not_found":
                        _breaker_record(prov.name, False)
                    if etype == "content_safety_unavailable":
                        # Upstream screening outage: avoid pointless inner retries or backup-key loops.
                        break
                    if etype == "rate_limit":
                        rl_wait = details["retry_after_s"]
                        if rl_wait is None:
                            rl_wait = TPM_RATE_LIMIT_WAIT_S if too_large_429 else MIN_RATE_LIMIT_WAIT_S
                        last_retry_after = rl_wait
                        if has_next_provider:
                            # Immediately fail over to the next provider instead of burning TPM retries.
                            logger.info("rate_limit (429) on %s; failing over immediately to next provider",
                                        prov.name)
                            break
                        if too_large_429 or rl_wait > 6.0:
                            # Do not tight-loop inside a single TPM window; let job queue honor retry_after_s.
                            logger.warning("rate_limit (429) on %s; backing off %.1fs (not tight-looping)",
                                           prov.name, rl_wait)
                            break
                    if etype in ("auth_or_quota", "model_not_found", "validation_error") and multi_provider:
                        break
                    if _breaker_open(prov.name):
                        logger.warning("circuit_open for provider %s after %d consecutive failures",
                                       prov.name, BREAKER_FAILS)
                        break
                    attempt += 1
                    if attempt <= n_retry:
                        sleep_s = min(2 * attempt, 6)
                        if ask_deadline - time.monotonic() <= sleep_s + 1.0:
                            budget_exhausted = True
                            break
                        time.sleep(sleep_s)
            if budget_exhausted:
                break
        if len(route) == 1:
            if breaker_skipped:
                raise ProviderError("model call skipped: " + "; ".join(errors[-3:]),
                                    transient=False, kind="circuit_open")
            if budget_exhausted and not last_transient:
                raise ProviderError("model call failed: " + "; ".join(errors[-3:]),
                                    transient=False, kind=last_kind)
            raise ProviderError("model call failed: " + "; ".join(errors[-3:]),
                                transient=last_transient, kind=last_kind, retry_after_s=last_retry_after)
        if breaker_skipped == len(route):
            raise ProviderError("all providers skipped (circuit_open): " + "; ".join(errors[-6:]),
                                transient=False, kind="circuit_open")
        raise AllProvidersFailed("all providers failed: " + "; ".join(errors[-6:]),
                                 retry_after_s=last_retry_after)


def parse_json(text: str):
    """Extract the first JSON object/array from a model reply (handles ```json fences, prose)."""
    t = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if fence:
        t = fence.group(1).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    starts = [i for i in (t.find("{"), t.find("[")) if i != -1]
    if not starts:
        raise ValueError(f"No JSON found in model reply: {text[:200]!r}")
    start = min(starts)
    dec = json.JSONDecoder()
    obj, _ = dec.raw_decode(t[start:])
    return obj
