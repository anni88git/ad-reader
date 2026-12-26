"""Thin client for OpenAI-compatible vision-language endpoints (NVIDIA API Catalog, Groq,
Z.ai, Cloudflare Workers AI, OpenRouter, vLLM, DashScope). Handles image encoding,
per-provider token budgeting / rate limiting, circuit breakers, failover and JSON validation."""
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
from typing import Callable

import numpy as np
from openai import APIConnectionError, APITimeoutError, OpenAI, Timeout as OpenAITimeout

from . import preprocess as pp
from . import ratelimit
from .config import VLMConfig, verification_disabled, vlm_config

logger = logging.getLogger(__name__)

MIN_TIMEOUT_S = 45.0
DEFAULT_TIMEOUT_S = 45.0
MAX_TIMEOUT_S = 60.0
CONNECT_TIMEOUT_S = 10.0
WRITE_TIMEOUT_S = 15.0
POOL_TIMEOUT_S = 10.0

DEFAULT_ASK_BUDGET_S = 120.0
MAX_ASK_BUDGET_S = 180.0
MIN_PROVIDER_BUDGET_S = 10.0
MAX_ERROR_BODY_CHARS = 2048

NVIDIA_SAFETY_UNAVAILABLE_MSG = "content safety screening is temporarily unavailable"
IMAGE_TOKEN_ESTIMATE = 2048
MIN_RATE_LIMIT_WAIT_S = 20.0
TPM_RATE_LIMIT_WAIT_S = 30.0
LONG_429_THRESHOLD_S = 300.0
MAX_RETRY_AFTER_S = 86400.0
DEFERRAL_WINDOW_S = 600.0

# Breaker durations (seconds) per Section 5
SAFETY_OPEN_S = 600.0
TRANSIENT_OPEN_S = 180.0
AUTH_OPEN_S = 6 * 3600.0
GONE_OPEN_S = 24 * 3600.0

# Default consecutive failure threshold for timeout/connection/5xx/empty/bad-json/truncated
BREAKER_FAILS = 2
BREAKER_OPEN_S = int(TRANSIENT_OPEN_S)

_TRY_AGAIN_RE = re.compile(r"try again in\s+(\d+(?:\.\d+)?)\s*(ms|s|m|h)?", re.I)


@dataclass
class VLMReply:
    text: str
    model: str
    seconds: float
    tokens_in: int | None = None
    tokens_out: int | None = None
    provider: str = ""
    validated: bool = True
    finish_reason: str | None = None


class ProviderError(RuntimeError):
    """A model call failed. Exhausted chains always raise with `transient=True` and
    `retry_after_s` set to the soonest reopen time within 10 minutes (else None)."""
    def __init__(self, msg: str, transient: bool = True, kind: str = "transient",
                 retry_after_s: float | None = None):
        super().__init__(msg)
        self.transient = transient
        self.kind = kind
        self.retry_after_s = retry_after_s


class AllProvidersFailed(ProviderError):
    def __init__(self, msg: str, retry_after_s: float | None = None, kind: str = "all_providers_failed"):
        super().__init__(msg, transient=True, kind=kind, retry_after_s=retry_after_s)


class EmptyReply(RuntimeError):
    pass


class TruncatedReply(RuntimeError):
    pass


class InvalidReply(RuntimeError):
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


def _parse_retry_after(headers, text: str = "") -> float | None:
    """Parse Retry-After header (seconds or HTTP-date) or 'try again in Xs' in body.
    Clamped to [1, 86400] seconds."""
    raw = None
    if headers is not None and hasattr(headers, "get"):
        for key in ("retry-after", "Retry-After"):
            raw = headers.get(key)
            if raw:
                break
    if raw:
        s = str(raw).strip()
        try:
            secs = float(s)
            return max(1.0, min(MAX_RETRY_AFTER_S, secs))
        except ValueError:
            try:
                parsed = email.utils.parsedate_to_datetime(s)
                if parsed.tzinfo is None:
                    parsed = parsed.replace(tzinfo=dt.timezone.utc)
                secs = (parsed - dt.datetime.now(dt.timezone.utc)).total_seconds()
                return max(1.0, min(MAX_RETRY_AFTER_S, secs))
            except (TypeError, ValueError):
                pass
    if text:
        m = _TRY_AGAIN_RE.search(text)
        if m:
            val = float(m.group(1))
            unit = (m.group(2) or "s").lower()
            mult = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}.get(unit, 1.0)
            return max(1.0, min(MAX_RETRY_AFTER_S, val * mult))
    return None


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
    retry_after_s = _parse_retry_after(headers, f"{message} {body}")
    return {
        "status_code": code,
        "req_ids": req_ids,
        "retry_after_s": retry_after_s,
        "body": body,
        "message": message,
        "exc_type": type(e).__name__,
    }


def _classify(e: Exception, multi_provider: bool = False) -> tuple[str, int | None, bool]:
    """(error_type, http_status, counts_as_failure_for_transient_breaker)."""
    details = _extract_error_details(e)
    code = details["status_code"]
    name = details["exc_type"]
    combined = f"{details['message']} {details['body']}".lower()
    if isinstance(e, ContentBlocked):
        return "content_blocked", code, False
    if isinstance(e, TruncatedReply):
        return "truncated_reply", code, True
    if isinstance(e, InvalidReply):
        return "invalid_json", code, True
    if NVIDIA_SAFETY_UNAVAILABLE_MSG in combined and code in (503, None):
        return "content_safety_unavailable", code or 503, False   # handled with dedicated 600s breaker
    if code in (401, 402, 403):
        return "auth_or_quota", code, False                      # handled with dedicated 6h breaker
    if code == 429:
        return "rate_limit", code, False                         # handled via ratelimit.block (no failure count)
    if code in (404, 410):
        return "model_gone", code, False                         # handled with dedicated 24h breaker
    if code is not None and code >= 500:
        return "server_error", code, True
    if code == 413:
        return "payload_too_large", code, False
    if code == 415:
        return "unsupported_media_type", code, False
    if code == 422:
        return "validation_error", code, False
    if code is not None:
        return "bad_request", code, False
    if "Timeout" in name or isinstance(e, (TimeoutError, APITimeoutError)):
        return "timeout", None, True
    if "Connection" in name or isinstance(e, (ConnectionError, APIConnectionError)):
        return "connection", None, True
    if isinstance(e, EmptyReply):
        return "empty_reply", None, True
    if isinstance(e, (ValueError, TypeError)) or "Validation" in name:
        return "validation_error", None, False
    return name, None, False


# ---------------------------------------------------------------------------- circuit breakers
# provider_name -> [consecutive_failures, open_until, reason]
_BREAKER: dict[str, list] = {}
# group_name -> [open_until, reason]
_GROUP_BREAKER: dict[str, list] = {}
# group_name -> set of provider names that returned 503 content safety
_SAFETY_MODELS: dict[str, set[str]] = {}


def _breaker_clear() -> None:
    """Clear all provider/group breakers and limiter state (used by tests)."""
    _BREAKER.clear()
    _GROUP_BREAKER.clear()
    _SAFETY_MODELS.clear()
    ratelimit.reset()


def _breaker_remaining(name: str, group: str | None = None, now: float | None = None) -> tuple[float, str]:
    now = time.time() if now is None else now
    rem, reason = 0.0, ""
    st = _BREAKER.get(name)
    if st and st[1] > now:
        rem, reason = st[1] - now, st[2] if len(st) > 2 else "circuit_open"
    if group:
        gst = _GROUP_BREAKER.get(group)
        if gst and gst[0] > now and (gst[0] - now) > rem:
            rem, reason = gst[0] - now, gst[1]
    return rem, reason


def _breaker_open(name: str, group: str | None = None) -> bool:
    rem, _ = _breaker_remaining(name, group)
    return rem > 0


def _breaker_open_for(name: str, duration_s: float, reason: str) -> None:
    until = time.time() + max(1.0, float(duration_s))
    st = _BREAKER.setdefault(name, [0, 0.0, ""])
    if until > st[1]:
        st[1] = until
        st[2] = reason


def _group_open_for(group: str, duration_s: float, reason: str) -> None:
    until = time.time() + max(1.0, float(duration_s))
    gst = _GROUP_BREAKER.setdefault(group, [0.0, ""])
    if until > gst[0]:
        gst[0] = until
        gst[1] = reason


def _breaker_record(name: str, ok: bool, group: str | None = None) -> None:
    st = _BREAKER.setdefault(name, [0, 0.0, ""])
    if ok:
        st[0], st[1], st[2] = 0, 0.0, ""
        if group:
            _SAFETY_MODELS.pop(group, None)
            gst = _GROUP_BREAKER.get(group)
            if gst:
                gst[0], gst[1] = 0.0, ""
    else:
        st[0] += 1
        if st[0] >= BREAKER_FAILS:
            st[1] = time.time() + TRANSIENT_OPEN_S
            st[2] = "circuit_open"


def _record_safety_outage(prov_name: str, group: str | None) -> None:
    _breaker_open_for(prov_name, SAFETY_OPEN_S, "content_safety_unavailable")
    if group:
        hits = _SAFETY_MODELS.setdefault(group, set())
        hits.add(prov_name)
        if len(hits) >= 2:
            _group_open_for(group, SAFETY_OPEN_S, "content_safety_unavailable")
            logger.warning("circuit_open for group %s (%.0fs) after %d models hit 503 content safety",
                           group, SAFETY_OPEN_S, len(hits))


def _env_float(k: str, d: float) -> float:
    try:
        return float(os.getenv(k, d))
    except ValueError:
        return d


class VLMClient:
    """Calls go through a chain of providers (adreader/providers.py) with per-provider
    payload settings, a process-wide sliding-window rate limiter, failure-specific circuit
    breakers (including group breakers), backup-key switching, and optional in-loop JSON
    validation. Exhausting the chain always raises `transient=True` with `retry_after_s` set
    to the soonest reopen time within 10 minutes (else None)."""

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
                           else _env_float("VLM_RETRIES_PER_PROVIDER", 0))
        if cfg is not None:
            extra_body = {"chat_template_kwargs": {"enable_thinking": False}} if (
                "nemotron" in (cfg.model or "").lower()
            ) else {}
            self.cfg = cfg
            self.providers = [Provider(name=cfg.backend, base_url=cfg.base_url, api_key_env="",
                                       model=cfg.model, verifier_model=cfg.verifier_model,
                                       validated=True, extra_body=extra_body)]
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

    def _extra_body(self, model: str, prov=None) -> dict:
        if prov is not None:
            if prov.extra_body:
                return dict(prov.extra_body)
            return {}
        # Env-only / direct fallback when no Provider object is passed
        if "nemotron" in model.lower():
            return {"chat_template_kwargs": {"enable_thinking": False}}
        return {}

    def _route(self, model: str | None) -> list[tuple]:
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
            if m and not (role == "verify" and m == p.model):
                out.append((p, m, role))
        return out

    def _build_messages(self, images: list[np.ndarray], prompt_text: str, system: str | None,
                        max_side: int, quality: int = 92) -> list[dict]:
        content = []
        for img in images:
            b64 = base64.b64encode(pp.to_jpeg_bytes(img, max_long_side=max_side, quality=quality)).decode()
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        content.append({"type": "text", "text": prompt_text})
        return ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": content}]

    def _candidate_wait(self, waits: list[float]) -> float | None:
        valid = [w for w in waits if w is not None and w > 0]
        if not valid:
            return None
        soonest = min(valid)
        return soonest if soonest <= DEFERRAL_WINDOW_S else None

    def ask(
        self,
        images: list[np.ndarray],
        prompt: str | Callable[[str], str],
        system: str | None = None,
        model: str | None = None,
        max_tokens: int = 4096,
        max_side: int = 2048,
        retries: int | None = None,
        deadline: float | None = None,
        validator: Callable[[str], None] | None = None,
    ) -> VLMReply:
        from . import usage
        n_retry = self.retries if retries is None else min(retries, self.retries)
        ask_deadline = deadline if deadline is not None else (time.monotonic() + self.ask_budget_s)
        errors: list[str] = []
        reopen_waits: list[float] = []
        route = self._route(model)
        if not route:
            raise ProviderError("verification disabled (no verifier route)",
                                transient=False, kind="verification_disabled")
        multi_provider = len(route) > 1
        breaker_skipped = 0
        rate_skipped = 0
        budget_exhausted = False
        last_kind = "all_providers_failed"
        msg_cache: dict[tuple[int, int, str], tuple[list[dict], str]] = {}

        for prov, m, role in route:
            limit_key = prov.group or prov.name
            b_rem, b_reason = _breaker_remaining(prov.name, prov.group)
            if b_rem > 0:
                reopen_waits.append(b_rem)
                msg = f"{prov.name}: skipped ({b_reason or 'circuit_open'}; retry in {int(b_rem)} s)"
                logger.warning("VLM call skipped: %s", msg)
                errors.append(msg)
                breaker_skipped += 1
                continue

            remaining = ask_deadline - time.monotonic()
            if remaining < MIN_PROVIDER_BUDGET_S:
                budget_exhausted = True
                msg = f"{prov.name}/{m}: skipped (under {MIN_PROVIDER_BUDGET_S:.0f}s budget remaining)"
                logger.warning("VLM ask stopped: %s", msg)
                errors.append(msg)
                break

            profile = getattr(prov, "prompt_profile", "full") or "full"
            prov_max_side = getattr(prov, "max_side", max_side) or max_side
            prov_quality = getattr(prov, "jpeg_quality", 92) or 92
            prov_max_tokens = getattr(prov, "max_tokens", max_tokens) or max_tokens
            eff_max_side = min(max_side, prov_max_side)
            eff_quality = prov_quality
            eff_max_tokens = min(max_tokens, prov_max_tokens)

            cache_key = (eff_max_side, eff_quality, profile)
            if cache_key not in msg_cache:
                prompt_text = prompt(profile) if callable(prompt) else prompt
                msg_cache[cache_key] = (
                    self._build_messages(images, prompt_text, system, eff_max_side, eff_quality),
                    prompt_text,
                )
            messages, prompt_text = msg_cache[cache_key]

            # Estimate tokens for sliding-window rate limiter (image = 2048/img, text = chars/2)
            est_in = len(images) * IMAGE_TOKEN_ESTIMATE + ratelimit.estimate_text_tokens(system or "") + \
                     ratelimit.estimate_text_tokens(prompt_text)
            est_total = est_in + eff_max_tokens
            res, rl_wait, rl_reason = ratelimit.try_acquire(
                limit_key,
                est_total,
                tpm=getattr(prov, "tpm", None),
                rpm=getattr(prov, "rpm", None),
                rpd=getattr(prov, "rpd", None),
            )
            if res is None:
                wait_s = float(rl_wait or MIN_RATE_LIMIT_WAIT_S)
                reopen_waits.append(wait_s)
                msg = f"{prov.name}: rate-limited ({rl_reason}; retry in {int(wait_s)} s)"
                logger.warning("VLM call deferred: %s", msg)
                errors.append(msg)
                rate_skipped += 1
                last_kind = "rate_limit"
                continue

            with ratelimit.hold(res):
                attempt = 0
                actual_tokens: int | None = None
                while attempt <= n_retry:
                    remaining = ask_deadline - time.monotonic()
                    if remaining < MIN_PROVIDER_BUDGET_S and attempt > 0:
                        budget_exhausted = True
                        msg = f"{prov.name}/{m}: wall_clock_budget exhausted ({self.ask_budget_s:.0f}s limit)"
                        logger.warning("VLM ask stopped: %s", msg)
                        errors.append(msg)
                        break
                    t = time.perf_counter()
                    try:
                        sampling = {"temperature": 0, "top_p": 1}
                        if "kimi" in m.lower():
                            sampling = {"temperature": 0.6, "top_p": 0.95}
                        call_timeout = _build_timeout(min(self.timeout_s, max(5.0, remaining)))
                        kw = {
                            "model": m,
                            "messages": messages,
                            **sampling,
                            "max_tokens": eff_max_tokens,
                            "timeout": call_timeout,
                        }
                        extra_body = self._extra_body(m, prov)
                        if extra_body:
                            kw["extra_body"] = extra_body
                        if getattr(prov, "json_mode", False) and role == "extract":
                            kw["response_format"] = {"type": "json_object"}
                        r = self._client(prov).chat.completions.create(**kw)
                        u = getattr(r, "usage", None)
                        ti, to = getattr(u, "prompt_tokens", None), getattr(u, "completion_tokens", None)
                        if ti is not None or to is not None:
                            actual_tokens = (ti or 0) + (to or 0)
                            ratelimit.settle(res, actual_tokens)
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
                        if finish_reason == "length":
                            raise TruncatedReply(f"response truncated (finish_reason=length, max_tokens={eff_max_tokens})")
                        raw_text = getattr(msg_obj, "content", None)
                        text = (raw_text if isinstance(raw_text, str) else str(raw_text)) if raw_text is not None else ""
                        if not text.strip():
                            raise EmptyReply(f"empty response (finish_reason={finish_reason})")
                        if validator is not None:
                            try:
                                validator(text)
                            except Exception as ve:
                                raise InvalidReply(f"invalid model reply: {ve}") from ve
                        sec = round(time.perf_counter() - t, 2)
                        usage.log(prov.name, m, role, True, latency_s=sec, tokens_in=ti, tokens_out=to,
                                  cost_usd=prov.cost(ti, to))
                        _breaker_record(prov.name, True, prov.group)
                        return VLMReply(
                            text=text,
                            model=m,
                            seconds=sec,
                            tokens_in=ti,
                            tokens_out=to,
                            provider=prov.name,
                            validated=bool(prov.validated),
                            finish_reason=finish_reason,
                        )
                    except Exception as e:
                        sec = round(time.perf_counter() - t, 2)
                        details = _extract_error_details(e)
                        etype, code, counts_fail = _classify(e, multi_provider=multi_provider)
                        last_kind = etype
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
                            "VLM call failed (%s/%s role=%s latency=%.2fs status=%s req=%s exc=%s kind=%s): "
                            "message=%s body=%s",
                            prov.name, m, role, sec, code, req_info or "-", details["exc_type"],
                            etype, details["message"], body_text or "-",
                        )
                        usage.log(prov.name, m, role, False, error_type=etype, http_status=code,
                                  error_message=err_line, response_body=body_text or None, latency_s=sec)
                        errors.append(err_line)
                        too_large_429 = _is_request_too_large_429(code, details["message"], body_text)

                        # Backup key retry for 401/402/403 (and non-shared 429) once before failing over
                        if etype in ("auth_or_quota", "rate_limit") and not too_large_429:
                            # Same Groq org shares limits across backup keys
                            shared_org = "groq" in prov.name.lower() or "api.groq.com" in (prov.base_url or "").lower()
                            if not (etype == "rate_limit" and shared_org):
                                i = self._key_idx.get(prov.name, 0)
                                if i + 1 < len(self._keys[prov.name]) and (ask_deadline - time.monotonic()) >= MIN_PROVIDER_BUDGET_S:
                                    self._key_idx[prov.name] = i + 1
                                    logger.info("switching to backup key for provider %s after %s", prov.name, etype)
                                    continue

                        # --- Exact Section 5 failure policy ---
                        if etype == "content_safety_unavailable":
                            _record_safety_outage(prov.name, prov.group)
                            reopen_waits.append(SAFETY_OPEN_S)
                            break
                        if etype == "rate_limit":
                            rl_w = details["retry_after_s"]
                            if rl_w is None:
                                rl_w = TPM_RATE_LIMIT_WAIT_S if too_large_429 else MIN_RATE_LIMIT_WAIT_S
                            ratelimit.block(limit_key, rl_w, "quota_reset" if rl_w > LONG_429_THRESHOLD_S else "rate_limit")
                            reopen_waits.append(rl_w)
                            break
                        if etype == "auth_or_quota":
                            _breaker_open_for(prov.name, AUTH_OPEN_S, "auth_or_quota")
                            reopen_waits.append(AUTH_OPEN_S)
                            break
                        if etype == "model_gone":
                            _breaker_open_for(prov.name, GONE_OPEN_S, "model_gone")
                            reopen_waits.append(GONE_OPEN_S)
                            break
                        if etype in ("bad_request", "payload_too_large", "unsupported_media_type",
                                     "validation_error", "content_blocked"):
                            # Do not count against breaker; move straight to the next provider.
                            break
                        if counts_fail:
                            _breaker_record(prov.name, False, prov.group)
                            rem, _ = _breaker_remaining(prov.name, prov.group)
                            if rem > 0:
                                reopen_waits.append(rem)
                                logger.warning("circuit_open for provider %s (%.0fs) after %d failures",
                                               prov.name, rem, BREAKER_FAILS)
                                break
                        else:
                            # Unknown exception: move to next provider without tripping breaker
                            break

                        attempt += 1
                        if attempt <= n_retry:
                            sleep_s = min(2 * attempt, 6)
                            if ask_deadline - time.monotonic() <= sleep_s + MIN_PROVIDER_BUDGET_S:
                                budget_exhausted = True
                                break
                            time.sleep(sleep_s)
                if actual_tokens is not None:
                    ratelimit.settle(res, actual_tokens)
            if budget_exhausted:
                break

        retry_after_s = self._candidate_wait(reopen_waits)
        if breaker_skipped == len(route):
            raise AllProvidersFailed(
                "all providers skipped (circuit_open): " + "; ".join(errors[-6:]),
                retry_after_s=retry_after_s,
                kind="circuit_open",
            )
        if rate_skipped == len(route):
            raise AllProvidersFailed(
                "all providers rate-limited: " + "; ".join(errors[-6:]),
                retry_after_s=retry_after_s,
                kind="rate_limit",
            )
        if len(route) == 1:
            raise ProviderError(
                "model call failed: " + "; ".join(errors[-3:]),
                transient=True,
                kind=last_kind,
                retry_after_s=retry_after_s,
            )
        raise AllProvidersFailed(
            "all providers failed: " + "; ".join(errors[-6:]),
            retry_after_s=retry_after_s,
        )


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
