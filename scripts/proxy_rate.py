"""Cross-process request limiter for the shared LLM proxy (stdlib only).

The proxy enforces a per-user requests/minute cap shared by every process
and key. All callers on this machine acquire a slot from one flock-protected
timestamp file before each request, so parallel runners stay under the cap.
"""
from __future__ import annotations

import fcntl
import json
import os
import time

RATE_FILE = os.environ.get("P2S_RATE_FILE", "/tmp/p2s_proxy_rate.json")
RPM = int(os.environ.get("P2S_RPM", "50"))


def acquire() -> None:
    while True:
        with open(RATE_FILE, "a+", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            try:
                stamps = json.loads(f.read() or "[]")
            except json.JSONDecodeError:
                stamps = []
            now = time.time()
            stamps = [t for t in stamps if now - t < 60.0]
            if len(stamps) < RPM:
                stamps.append(now)
                f.seek(0)
                f.truncate()
                f.write(json.dumps(stamps))
                return
            wait = 60.0 - (now - min(stamps)) + 0.05
        time.sleep(max(wait, 0.05))


def is_rate_limit(exc: BaseException) -> bool:
    text = f"{type(exc).__name__} {exc}"
    return "RateLimit" in text or "429" in text or "throttling" in text


def limited(fn, *, attempts: int = 8):
    """Wrap a request function: take a slot first, back off on 429s."""
    def wrapper(*args, **kwargs):
        for attempt in range(attempts):
            acquire()
            try:
                return fn(*args, **kwargs)
            except Exception as exc:  # noqa: BLE001
                if not is_rate_limit(exc) or attempt == attempts - 1:
                    raise
                time.sleep(min(60.0, 10.0 * (attempt + 1)))
        raise RuntimeError("unreachable")
    return wrapper
