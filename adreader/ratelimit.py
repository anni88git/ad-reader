"""Process-wide per-provider rate limiter and concurrency lock.

Shared across worker threads and Streamlit UI threads (`find_ads`, `run_here`).
Uses a 60 s sliding window reserving estimated input tokens + `max_tokens` against
90% of configured TPM (plus optional RPM / RPD caps), and honors server-provided
`blocked_until` windows (e.g. `Retry-After` up to 24 h).
"""
from __future__ import annotations

import threading
import time
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field

WINDOW_S = 60.0
DAY_S = 86400.0
TPM_HEADROOM = 0.90
MAX_WAIT_S = 86400.0


def estimate_text_tokens(text: str) -> int:
    """Conservative estimate (characters / 2) for JSON prompts & multilingual text."""
    return max(1, (len(text) + 1) // 2) if text else 0


@dataclass
class Reservation:
    provider: str
    ts: float
    tokens: int
    req_counted: bool = True
    released: bool = False


@dataclass
class _ProviderState:
    lock: threading.Lock = field(default_factory=threading.Lock)
    in_flight: bool = False
    token_events: deque[tuple[float, int]] = field(default_factory=deque)   # (ts, tokens)
    req_events_min: deque[float] = field(default_factory=deque)
    req_events_day: deque[float] = field(default_factory=deque)
    blocked_until: float = 0.0
    block_reason: str = ""


_STATE_GUARD = threading.Lock()
_STATES: dict[str, _ProviderState] = {}


def _state(key: str) -> _ProviderState:
    with _STATE_GUARD:
        st = _STATES.get(key)
        if st is None:
            st = _ProviderState()
            _STATES[key] = st
        return st


def _prune(st: _ProviderState, now: float) -> None:
    min_cutoff = now - WINDOW_S
    day_cutoff = now - DAY_S
    while st.token_events and st.token_events[0][0] <= min_cutoff:
        st.token_events.popleft()
    while st.req_events_min and st.req_events_min[0] <= min_cutoff:
        st.req_events_min.popleft()
    while st.req_events_day and st.req_events_day[0] <= day_cutoff:
        st.req_events_day.popleft()


def reset(key: str | None = None) -> None:
    """Clear limiter state (primarily for tests)."""
    with _STATE_GUARD:
        if key is None:
            _STATES.clear()
        else:
            _STATES.pop(key, None)


def blocked_remaining(key: str, now: float | None = None) -> tuple[float, str]:
    now = time.time() if now is None else now
    st = _state(key)
    with st.lock:
        if st.blocked_until > now:
            return st.blocked_until - now, st.block_reason
        return 0.0, ""


def block(key: str, wait_s: float, reason: str = "rate_limit", now: float | None = None) -> float:
    """Block a provider key for `wait_s` seconds (clamped to [1, 24h]). Returns unblock timestamp."""
    now = time.time() if now is None else now
    clamped = max(1.0, min(MAX_WAIT_S, float(wait_s)))
    until = now + clamped
    st = _state(key)
    with st.lock:
        if until > st.blocked_until:
            st.blocked_until = until
            st.block_reason = reason
        return st.blocked_until


def try_acquire(
    key: str,
    est_tokens: int,
    *,
    tpm: int | None = None,
    rpm: int | None = None,
    rpd: int | None = None,
    now: float | None = None,
) -> tuple[Reservation | None, float | None, str]:
    """Non-blocking attempt to reserve a slot and token budget.

    Returns `(reservation, None, "")` on success, or `(None, retry_after_s, reason)` when
    the provider is busy, blocked, or out of window budget. Does not sleep.
    """
    now = time.time() if now is None else now
    st = _state(key)
    with st.lock:
        _prune(st, now)
        if st.blocked_until > now:
            return None, st.blocked_until - now, st.block_reason or "blocked"
        if st.in_flight:
            return None, 2.0, "in_flight"
        if rpm and len(st.req_events_min) >= rpm:
            wait = max(1.0, (st.req_events_min[0] + WINDOW_S) - now)
            return None, wait, "rpm_limit"
        if rpd and len(st.req_events_day) >= rpd:
            wait = max(1.0, (st.req_events_day[0] + DAY_S) - now)
            return None, wait, "rpd_limit"
        if tpm:
            budget = int(tpm * TPM_HEADROOM)
            used = sum(tok for _, tok in st.token_events)
            # Only block if current usage + est_tokens exceeds budget (if a single call
            # itself exceeds budget on an empty window, let it run once rather than deadlock).
            if used > 0 and used + est_tokens > budget:
                # Find earliest timestamp that frees enough tokens
                needed = used + est_tokens - budget
                freed = 0
                wait = WINDOW_S
                for ts, tok in st.token_events:
                    freed += tok
                    if freed >= needed:
                        wait = max(1.0, (ts + WINDOW_S) - now)
                        break
                return None, wait, "tpm_limit"
            if used == 0 and est_tokens > budget:
                return None, WINDOW_S, "tpm_exceeds_budget"
        # Reserve slot
        st.in_flight = True
        tok = max(0, int(est_tokens))
        st.token_events.append((now, tok))
        st.req_events_min.append(now)
        st.req_events_day.append(now)
        return Reservation(provider=key, ts=now, tokens=tok), None, ""


def settle(res: Reservation, actual_tokens: int | None = None) -> None:
    """Release in-flight flag and replace reserved estimate with actual token usage."""
    if res.released:
        return
    st = _state(res.provider)
    with st.lock:
        res.released = True
        st.in_flight = False
        if actual_tokens is not None and actual_tokens >= 0:
            # Update the matching reservation entry in place if still inside the window
            for idx in range(len(st.token_events) - 1, -1, -1):
                ts, tok = st.token_events[idx]
                if ts == res.ts and tok == res.tokens:
                    st.token_events[idx] = (ts, int(actual_tokens))
                    res.tokens = int(actual_tokens)
                    break


@contextmanager
def hold(res: Reservation):
    """Ensure a reservation is always released even on exception."""
    try:
        yield res
    finally:
        settle(res)
